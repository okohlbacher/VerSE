// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer:  $
// $Authors: Raphael Förster $
// --------------------------------------------------------------------------

// Private header of VerSEAlgorithm and FragmentIndex: threads whose OpenMP threads are kept from job to job. Not installed.

#pragma once

#include <OpenMS/CONCEPT/LogStream.h>
#include <OpenMS/SYSTEM/SysInfo.h>

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
  #include <omp.h> // KMP_VERSION_MAJOR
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
      /// @p team: the OpenMP threads that the job starts with (a thread that ran such a job before has them already)
      template <typename F>
      explicit OmpRootThread(F&& f, const int team = 0) : job_(std::make_shared<Job_>())
      {
        job_->run = std::function<void()>(std::forward<F>(f));
        Worker_* worker = nullptr;
        {
          Pool_& pool = pool_();
          std::lock_guard<std::mutex> lock(pool.mutex);
          const auto idle = std::find_if(pool.idle.rbegin(), pool.idle.rend(), [team](const Worker_* w) { return w->team == team; });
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
      explicit OmpRootThread(F&& f, int /*team*/ = 0) : std::thread(std::forward<F>(f)) {}
    };
#endif
  } // namespace Internal::VerSEAlgorithmHelpers
} // namespace OpenMS
