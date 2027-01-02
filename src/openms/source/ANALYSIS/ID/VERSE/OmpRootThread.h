// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// Private header of VerSEAlgorithm and FragmentIndex: threads whose OpenMP threads are kept from job to job. Not installed.

#pragma once

#include <OpenMS/ANALYSIS/ID/VERSE/VerSEResources.h>
#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
  #include <omp.h> // KMP_VERSION_MAJOR
#endif
#ifdef __linux__
  #include <sched.h>
#endif

namespace OpenMS
{
  namespace Internal::VerSEAlgorithmHelpers
  {
    /// The OpenMP threads of the calling helper thread. Not on a runtime that keeps one number of threads for the process
    /// (SysInfo::ompThreadCountIsGlobal(), MSVC's vcomp): there it would change the teams of all threads, and every team
    /// keeps the number of the process.
    inline void setThreadsOfHelper([[maybe_unused]] int threads)
    {
#ifdef _OPENMP
      if (!SysInfo::ompThreadCountIsGlobal()) { omp_set_num_threads(threads); }
#endif
    }

    // The processors (NUMA nodes) of the machine, on Linux. The memory of a processor is slower to reach from another one, and a page belongs
    // to the processor whose thread touches it first. So where several files are searched at a time, each is read, searched and post-processed on
    // one processor (353 HLA class II runs on 2 x 32 cores: 18 % less CPU time).
    struct Processor
    {
      static constexpr int ALL = -1;

      /// The number of processors, if the process may use about as many CPUs on each, at least @p threads; else 1. Asked before a thread stays on one
      static int count([[maybe_unused]] const int threads)
      {
#ifdef __linux__
        const std::vector<cpu_set_t>& sets = cpus_();
        if (sets.size() < 3) { return 1; }
        const auto [least, most] = std::minmax_element(sets.begin() + 1, sets.end(), [](const cpu_set_t& a, const cpu_set_t& b) { return CPU_COUNT(&a) < CPU_COUNT(&b); });
        if (CPU_COUNT(&*least) >= threads && 10 * CPU_COUNT(&*least) >= 9 * CPU_COUNT(&*most)) { return static_cast<int>(sets.size()) - 1; }
#endif
        return 1;
      }

      /// The calling thread stays on @p processor from now on, and so do the threads that it starts (its OpenMP threads, too). ALL: on none
      static void stay(const int processor)
      {
        of_thread_ = processor;
#ifdef __linux__
        const std::vector<cpu_set_t>& sets = cpus_();
        if (sets.size() >= 3) { sched_setaffinity(0, sizeof(cpu_set_t), &sets[processor + 1]); } // (if it fails, the thread is as fast as without)
#endif
      }

#ifdef _OPENMP
      /// A CPU search uses the whole team after its file was read on one processor.
      static void releaseTeam()
      {
        if (ofThread() == ALL) return;
#pragma omp parallel
        stay(ALL);
      }
#endif

      /// The processor of the calling thread, or ALL
      static int ofThread() { return of_thread_; }

    private:
      static inline thread_local int of_thread_ = ALL;
#ifdef __linux__
      /// The CPUs of the process, then those of them on each processor (none if they cannot be read)
      static const std::vector<cpu_set_t>& cpus_()
      {
        static const std::vector<cpu_set_t> sets = []()
        {
          std::vector<cpu_set_t> found(1);
          if (sched_getaffinity(0, sizeof(cpu_set_t), &found[0]) != 0) { return std::vector<cpu_set_t>(); } // (more CPUs than the set holds)
          for (int node = 0; node < 64; ++node)
          {
            std::ifstream list("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist"); // (e.g. 0-31,64-95)
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            for (int first = 0; list >> first; list.get())
            {
              int last = first;
              if (list.peek() == '-') { list.get(); list >> last; }
              for (int cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) { if (CPU_ISSET(cpu, &found[0])) { CPU_SET(cpu, &cpus); } }
            }
            if (CPU_COUNT(&cpus) > 0) { found.push_back(cpus); }
          }
          return found;
        }();
        return sets;
      }
#endif
    };

    // A thread for a job that runs OpenMP tasks (a file in flight: the FragmentIndex search, Percolator's cross-validation),
    // with the part of std::thread's interface used here. With LLVM's OpenMP runtime (libomp: Clang, macOS; its omp.h
    // defines KMP_VERSION_MAJOR) a thread that starts a parallel region is an OpenMP root, and when it ends libomp reaps it
    // (__kmp_reap_thread): it frees the thread's task memory (__kmp_free_fast_memory) and its descriptor. A worker that ran
    // and freed a task that the root allocated keeps it in a free list of the root's blocks (___kmp_fast_free:
    // th_free_list_other), which it hands back to the root only when it frees a task of another thread: then it walks freed
    // memory and writes to the freed descriptor (use after free: a crash in ___kmp_fast_free <- __kmp_free_task_and_ancestors,
    // or other memory corrupted). So with libomp the job runs on a thread of a process-wide set that never ends: an idle one,
    // else a new one (at most as many as ever ran at once). The job's callable is destroyed on that thread before join()
    // returns, as with std::thread. With GNU OpenMP, which keeps no task memory per root thread, for speed: a thread that ends
    // takes its OpenMP threads with it, and the next job waits until its own are started. MSVC: a std::thread.
#if defined(_OPENMP) && (defined(KMP_VERSION_MAJOR) || !defined(OPENMS_WINDOWSPLATFORM))
    class OmpRootThread
    {
    public:
      OmpRootThread() = default;
      /// @p team: the OpenMP threads that the job starts with (a thread that ran such a job before has them already); @p processor: where
      /// they stay
      template <typename F>
      explicit OmpRootThread(F&& f, const int team = 0, const int processor = Processor::ofThread()) : job_(std::make_shared<Job_>())
      {
        job_->run = std::function<void()>(std::forward<F>(f));
        Worker_* worker = nullptr;
        {
          Pool_& pool = pool_();
          std::lock_guard<std::mutex> lock(pool.mutex);
          const auto idle = std::find_if(pool.idle.rbegin(), pool.idle.rend(), [team, processor](const Worker_* w) { return w->team == team && w->processor == processor; });
          if (idle != pool.idle.rend())
          {
            worker = *idle;
            pool.idle.erase(std::next(idle).base());
          }
        }
        if (worker == nullptr)
        {
          worker = new Worker_(); // (never destroyed: the thread never ends)
          worker->team = team;
          worker->processor = processor;
          std::thread(&OmpRootThread::loop_, worker).detach(); // (std::system_error as std::thread's constructor)
        }
        {
          std::lock_guard<std::mutex> lock(worker->mutex);
          worker->job = job_;
        }
        worker->cv.notify_one();
      }
      OmpRootThread(OmpRootThread&&) noexcept = default;
      OmpRootThread& operator=(OmpRootThread&& other) noexcept
      {
        if (joinable()) { std::terminate(); } // (as std::thread)
        job_ = std::move(other.job_);
        return *this;
      }
      OmpRootThread(const OmpRootThread&) = delete;
      OmpRootThread& operator=(const OmpRootThread&) = delete;
      ~OmpRootThread() { if (joinable()) { std::terminate(); } } // (as std::thread)

      bool joinable() const noexcept { return job_ != nullptr; }

      void join()
      {
        if (!joinable()) { throw std::system_error(std::make_error_code(std::errc::invalid_argument)); } // (as std::thread)
        std::unique_lock<std::mutex> lock(job_->mutex);
        job_->cv.wait(lock, [this]() { return job_->done; });
        lock.unlock();
        job_.reset();
      }

    private:
      struct Job_
      {
        std::function<void()> run;
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
      };
      struct Worker_
      {
        std::mutex mutex;
        std::condition_variable cv;
        std::shared_ptr<Job_> job;
        int team = 0;
        int processor = Processor::ALL;
      };
      struct Pool_
      {
        std::mutex mutex;
        std::vector<Worker_*> idle;
      };
      static Pool_& pool_()
      {
        static Pool_* const pool = new Pool_(); // (never destroyed: its threads may still return to it at the exit)
        return *pool;
      }
      static void loop_(Worker_* worker)
      {
        Processor::stay(worker->processor); // (also ALL: a new thread is where the one that started it is)
        while (true)
        {
          std::shared_ptr<Job_> job;
          {
            std::unique_lock<std::mutex> lock(worker->mutex);
            worker->cv.wait(lock, [worker]() { return worker->job != nullptr; });
            job = std::move(worker->job);
          }
          job->run(); // (an exception ends the process, as one that leaves the function of a std::thread)
          job->run = nullptr; // (the captures go here, before join() returns)
          worker->processor = Processor::ofThread(); // (the job may have left the one that it started on)
          try
          {
            // the next job logs a line that this one repeated, and the counts of repeated lines are written, as if the thread ended
            for (Logger::LogStream* log : {&getThreadLocalLogFatal(), &getThreadLocalLogError(), &getThreadLocalLogWarn(), &getThreadLocalLogInfo(), &getThreadLocalLogDebug()})
            {
              log->rdbuf()->clearCache();
            }
            Pool_& pool = pool_();
            std::lock_guard<std::mutex> lock(pool.mutex);
            pool.idle.push_back(worker); // (before done: a thread started after join() takes this one)
          }
          catch (...) {} // (no memory for a log line or for the list: no job takes this thread any more)
          {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->done = true;
          }
          job->cv.notify_all();
        }
      }

      std::shared_ptr<Job_> job_;
    };
#else
    struct OmpRootThread : std::thread
    {
      OmpRootThread() = default;
      template <typename F>
      explicit OmpRootThread(F&& f, int /*team*/ = 0, int /*processor*/ = 0) : std::thread(std::forward<F>(f)) {}
    };
#endif

    // The large parallel loops (preprocessing, scoring) that the searches of this process run at the moment: with several
    // files in flight, each with all threads oversubscribed the CPUs, and the loops waited at their ends for threads that
    // did not run. Counted while an object lives.
    struct ActiveLoop
    {
      static inline std::atomic<int> count{0};
      ActiveLoop() { ++count; }
      ActiveLoop(const ActiveLoop&) = delete;
      ActiveLoop& operator=(const ActiveLoop&) = delete;
      ~ActiveLoop() { --count; }

      /// The team of a loop (that counts itself) in a search with @p threads threads: its share, at least a third
      static int team(const int threads) { return std::max({1, threads / std::max(1, count.load()), (threads + 2) / 3}); }

      /// The threads of a loop (that counts itself) if all of them share @p threads: one more in turn, so that the
      /// remainder of the division works as well (8 loops of 64 threads with 21 each had 7 threads each: 56)
      static int share(const int threads)
      {
        static std::atomic<unsigned> turn {0};
        const int loops = std::max(1, count.load());
        return (threads + static_cast<int>(turn++ % loops)) / loops;
      }
    };

    // A thread that runs a closed search on the GPU (FragmentIndex::querySpectraOnGPU()): the short loops of its batches have
    // OpenMP threads of their own there (VerSEResources::feederThreads()), and the team of the calling thread keeps its size:
    // libgomp ends the threads that a smaller team leaves out and starts them again, which made the calibration of a file
    // nearly three times as long. What query throws is in error after join().
    template <typename F>
    OmpRootThread feederThread(F query, std::exception_ptr& error)
    {
      int threads = 1;
#ifdef _OPENMP
      threads = omp_get_max_threads();
#endif
      return OmpRootThread([query, threads, &error]()
      {
        setThreadsOfHelper(threads); // (as the calling thread; feederThreads() of them run)
        try { query(); }
        catch (...) { error = std::current_exception(); } // (it must not leave the thread)
      }, VerSEResources::feederThreads(threads));
    }
  } // namespace Internal::VerSEAlgorithmHelpers
} // namespace OpenMS
