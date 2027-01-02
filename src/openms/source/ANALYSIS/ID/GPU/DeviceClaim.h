// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// The devices of a search and their contexts. The driver is called through a DeviceDriver, that of a backend (FragmentCounter.cu,
// FragmentCounterMetal.mm) or that of a test, so that VerSEResources_test checks the claims on any machine. Plain C++17.
#include "DevicePlan.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace OpenMS::Internal::GPU
{
  /// The devices that the driver is to start, of those that nobody uses, in the order in which a search asks them: as many as are @p needed, each
  /// if @p take gets it for this process (another one that starts at the same time may have it), and one more, in place of one that fails
  /// or that is in use after all.
  inline std::vector<std::string> devicesToStart(const std::vector<std::string>& unused, const size_t needed, const std::function<bool(const std::string&)>& take)
  {
    std::vector<std::string> start, others;
    for (const std::string& device : unused) (start.size() < needed && take(device) ? start : others).push_back(device);
    // (from the end: the first ones may be those of other processes)
    for (; start.size() <= needed && !others.empty(); others.pop_back()) start.push_back(others.back());
    return start;
  }

  /// The calls of a driver that a claim needs. None throws, any may hang.
  struct DeviceDriver
  {
    virtual ~DeviceDriver() = default;
    /// The number of devices that a search needs, from the total memory of each
    using Needed = std::function<size_t(size_t)>;
    /// Before its first other call: keeps the driver from starting devices that are not needed (devicesToStart()), for the whole process.
    /// Returns the total memory in bytes of each device if that is known without a start of the driver, which takes 0.3 s and more (else 0)
    virtual size_t hideUnneeded(const Needed&) { return 0; }
    /// The total memory in bytes of each device (0: the driver does not tell); makes no context
    virtual std::vector<size_t> totalMemory() = 0;
    /// Whether the process has the context of @p device, made by any part of it (in doubt: yes)
    virtual bool hasContext(int device) = 0;
    /// The free memory in bytes of @p device (0 if it fails); makes its context, which takes 0.15 to 1 s. Sets @p total to its total memory, if the context tells
    virtual size_t freeMemory(int device, size_t& total) = 0;
    virtual void destroyContext(int device) = 0;
  };

  /**
    @brief The devices of the process, and what it knows of each: its total memory, whether its context was made here, who uses that, and
    whether the driver hangs

    Each call of the driver has a thread of its own, which is waited for up to a time limit. A device that has not answered then is left
    alone until it does.
  */
  class Devices
  {
  public:
    explicit Devices(std::shared_ptr<DeviceDriver> driver, int time_limit = int(TIMEOUT_S)) : driver_(std::move(driver)), time_limit_(time_limit) {}

    /// Asks the driver for the devices on a thread of its own, once in a process: its start takes 0.2 to 0.7 s, and who asks next waits for the rest
    void start(const DeviceDriver::Needed& needed = {})
    {
      std::call_once(start_once_, [&]() { beside([this, needed]()
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        list(needed);
      }); });
    }

    /// Runs @p work with the devices on a thread of its own, after that of the call before. (Without a thread for it, not at all)
    void beside(std::function<void()> work)
    {
      try { beside_ = std::async(std::launch::async, std::move(work)); }
      catch (...) {}
    }

    int number()
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      list();
      return int(cards_.size());
    }

    /// The total memory in bytes of the largest device (0: none, or the driver does not tell); makes no context. The first call of the driver
    /// leaves out the devices that are not @p needed. If it tells the memory without its start, that follows on a thread of its own (start()),
    /// and only who asks for the devices waits for it.
    size_t mostMemory(const DeviceDriver::Needed& needed = {})
    {
      if (const size_t told = toldMemory()) return told;
      std::unique_lock<std::mutex> lock(mutex_);
      if (needed && cards_.empty() && !hangs(listing_))
      {
        hide(needed);
        if (const size_t told = toldMemory())
        {
          lock.unlock();
          start();
          return told;
        }
      }
      list();
      size_t most = 0;
      for (const auto& card : cards_) most = std::max(most, card->total);
      return most;
    }

    /// The total memory in bytes of each device, if the driver told it before its start (else 0); never waits
    size_t toldMemory() const { return told_; }

    /// The total memory in bytes of @p device (0: the driver did not tell)
    size_t totalMemory(const int device)
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      return cards_.at(device)->total;
    }

    /// Whether the driver answers for no device
    bool allHang()
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      return hangs(listing_) || (!cards_.empty() && std::all_of(cards_.begin(), cards_.end(), [](const auto& card) { return hangs(card->call); }));
    }

    /// Destroys the contexts made here, after the last use of the devices (no call of the driver without one: it would start it; nor while
    /// another thread asks the devices: the end of the process releases them then)
    void releaseAll()
    {
      if (beside_.valid()) beside_.wait_for(std::chrono::seconds(10)); // (the process is not to end in a call of the driver)
      const std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
      for (int d = 0; lock.owns_lock() && d < int(cards_.size()); ++d) destroy(d);
    }

  private:
    friend class DeviceClaim;

    /// A call of the driver (its thread may outlive all who wait for it)
    struct Call
    {
      std::mutex mutex;
      std::condition_variable changed;
      bool returned = false;
    };

    struct Card
    {
      size_t total = 0;
      std::atomic<bool> made{false};  ///< its context, by a call from here
      std::shared_ptr<void> use = std::make_shared<char>(); ///< everyone who uses the context has a copy
      std::shared_ptr<Call> call;     ///< the last one
    };

    static bool hangs(const std::shared_ptr<Call>& call)
    {
      if (!call) return false;
      const std::lock_guard<std::mutex> lock(call->mutex);
      return !call->returned;
    }

    /// Runs @p work on a thread of its own, unless the call before (@p last) still hangs. False if it does not end in time.
    bool answers(std::shared_ptr<Call>& last, const std::string& what, std::function<void(DeviceDriver&)> work)
    {
      if (hangs(last)) return false;
      // (a driver that hangs for one device may do so for all: not the whole time for each)
      const bool again = std::any_of(cards_.begin(), cards_.end(), [](const auto& card) { return hangs(card->call); });
      const int seconds = again ? std::min(time_limit_, 10) : time_limit_;
      const auto call = std::make_shared<Call>();
      const auto run = [call, work = std::move(work), driver = driver_]()
      {
        try { work(*driver); }
        catch (...) {} // (no memory: as a device that fails)
        {
          const std::lock_guard<std::mutex> lock(call->mutex);
          call->returned = true;
        }
        call->changed.notify_all();
      };
      last = call;
      try { std::thread(run).detach(); }
      catch (...) { run(); } // (no thread, or no memory for it)
      std::unique_lock<std::mutex> lock(call->mutex);
      // (second by second: the clock goes on while the process is stopped)
      for (int s = 0; s < seconds && !call->returned; ++s) call->changed.wait_for(lock, std::chrono::seconds(1), [&call]() { return call->returned; });
      if (call->returned) return true;
      logMessage("The GPU driver did not answer within " + std::to_string(seconds) + " s: " + what + " is not used.");
      return false;
    }

    /// Before the first list(): leaves out the devices that are not @p needed
    void hide(const DeviceDriver::Needed& needed)
    {
      const auto total = std::make_shared<std::atomic<size_t>>(0);
      if (answers(listing_, "the GPU", [total, needed](DeviceDriver& driver) { *total = driver.hideUnneeded(needed); })) told_ = total->load();
    }

    /// The devices, once the driver has told them
    void list(const DeviceDriver::Needed& needed = {})
    {
      if (!cards_.empty()) return;
      if (needed) hide(needed);
      const auto total = std::make_shared<std::vector<size_t>>();
      const auto ask = [total](DeviceDriver& driver) { *total = driver.totalMemory(); };
      if (!answers(listing_, "the GPU", ask)) return;
      std::vector<std::shared_ptr<Card>> cards;
      for (const size_t bytes : *total)
      {
        cards.push_back(std::make_shared<Card>());
        cards.back()->total = bytes;
      }
      cards_ = std::move(cards);
    }

    size_t freeMemory(const int d)
    {
      const std::shared_ptr<Card> card = cards_[d];
      struct Memory { size_t free, total; };
      const auto memory = std::make_shared<Memory>(Memory{0, card->total});
      const bool answered = answers(card->call, "device " + std::to_string(d), [=](DeviceDriver& driver)
      {
        const bool had = driver.hasContext(d);
        memory->free = driver.freeMemory(d, memory->total);
        if (!had && driver.hasContext(d)) card->made = true;
      });
      if (!answered) return 0;
      card->total = memory->total;
      return memory->free;
    }

    /// Only a context that was made here: another part of the program may use its own
    bool destroy(const int d)
    {
      Card& card = *cards_[d];
      if (!card.made || !answers(card.call, "device " + std::to_string(d), [d](DeviceDriver& driver) { driver.destroyContext(d); })) return false;
      card.made = false;
      return true;
    }

    const std::shared_ptr<DeviceDriver> driver_;
    const int time_limit_; ///< s
    std::mutex mutex_; ///< of all below, also while the driver is asked: no other claim destroys a context then
    std::vector<std::shared_ptr<Card>> cards_;
    std::shared_ptr<Call> listing_;
    std::atomic<size_t> told_{0}; ///< the total memory of each device, from hideUnneeded() (0: not told)
    std::once_flag start_once_;
    std::future<void> beside_; ///< the last one of beside()
  };

  /**
    @brief The devices of one search: chosen once by their total and their free memory, and kept to its end

    Their contexts outlive the claim, for the next search of the process (Devices::releaseAll()), unless the search stays on the CPU (giveBack()).
  */
  class DeviceClaim
  {
  public:
    /// @p only: of these devices (none given: of all)
    explicit DeviceClaim(Devices& devices, std::vector<int> only = {}) : devices_(devices), only_(std::move(only)) {}

    /// Before the first choose(): with its several, it claims @p most devices that nobody else uses. The others get no context, unless one is lost.
    /// (It does not wait for the start of the driver.)
    void limit(const size_t most) { most_ = most; }

    size_t limit() const { return most_; }

    /**
      @brief The claimed device with the most free memory if it has @p required bytes, else -1

      The first call claims the device with the most free memory, and with @p several those as well that nobody else uses. Later ones ask
      further devices only if none of those claimed has the memory: each whose total memory is enough, as whoever used it may have left it.
      A lost one is asked if no other has the memory. If none has it, none stays claimed.
      @p free receives the free memory of each device when it was asked last (never: its total memory; empty without a device).
    */
    int choose(const size_t required, std::vector<size_t>& free, const bool several)
    {
      const std::lock_guard<std::mutex> lock(devices_.mutex_);
      devices_.list();
      for (size_t d = cards_.size(); d < devices_.cards_.size(); ++d) cards_.push_back({nullptr, devices_.cards_[d]->total, false});
      const int device = find(std::max<size_t>(required, 1), several); // (a device that fails has 0)
      free.clear();
      for (const Card& card : cards_) free.push_back(card.free);
      return device;
    }

    /// The first choose() of a search that takes up to @p most devices nobody else uses: it asks one, the others are claimed on a thread of
    /// their own (a context each, one after the other)
    int chooseAhead(std::vector<size_t>& free, const size_t most)
    {
      limit(1);
      const int device = choose(0, free, true);
      limit(std::numeric_limits<size_t>::max());
      if (device < 0 || rest_.valid()) return device;
      const auto claim_rest = [this, most]()
      {
        for (size_t d = 0;; ++d)
        {
          const std::lock_guard<std::mutex> lock(devices_.mutex_);
          if (d >= cards_.size()) return;
          if (size_t(std::count_if(cards_.begin(), cards_.end(), [](const Card& card) { return card.use && !card.lost; })) >= most) return;
          if (cards_[d].use || cards_[d].lost || cards_[d].free < devices_.cards_[d]->total / 10 * 9) continue; // (the last: choose() found it in use)
          cards_[d].free = devices_.freeMemory(int(d));
          cards_[d].use = devices_.cards_[d]->use;
          if (!idle(cards_[d].free, devices_.cards_[d]->total, 1)) leave(int(d));
        }
      };
      rest_ = std::async(std::launch::async, claim_rest).share();
      return device;
    }

    /// The other claimed devices that can search now: nobody else uses them, and they have @p required bytes
    std::vector<int> others(const int device, const size_t required)
    {
      if (rest_.valid()) rest_.wait();
      const std::lock_guard<std::mutex> lock(devices_.mutex_);
      std::vector<int> found;
      for (int d = 0; d < int(cards_.size()); ++d)
      {
        if (d == device || !cards_[d].use || cards_[d].lost) continue;
        cards_[d].free = devices_.freeMemory(d);
        if (idle(cards_[d].free, devices_.cards_[d]->total, required)) found.push_back(d);
      }
      return found;
    }

    /// For whoever has memory on @p device: no claim destroys its context before this is gone
    std::shared_ptr<void> use(const int device)
    {
      const std::lock_guard<std::mutex> lock(devices_.mutex_);
      return cards_.at(device).use;
    }

    /// @p device failed: the next choose() leaves it, with its context if nobody uses that any more
    void lose(const int device)
    {
      const std::lock_guard<std::mutex> lock(devices_.mutex_);
      cards_.at(device).lost = true;
    }

    /// The search stays on the CPU: destroys the contexts that nobody else uses, and returns their devices
    std::vector<int> giveBack()
    {
      if (rest_.valid()) rest_.wait();
      const std::lock_guard<std::mutex> lock(devices_.mutex_);
      std::vector<int> gone;
      for (int d = 0; d < int(cards_.size()); ++d)
      {
        if (leave(d)) gone.push_back(d);
      }
      return gone;
    }

  private:
    struct Card
    {
      std::shared_ptr<void> use;  ///< claimed
      size_t free = 0;            ///< when it was asked last (before: its total memory)
      bool lost = false;
    };

    int find(const size_t required, const bool several)
    {
      std::vector<int> further;
      for (int d = 0; d < int(cards_.size()); ++d)
      {
        if (cards_[d].lost) leave(d);
        if (cards_[d].use) cards_[d].free = devices_.freeMemory(d);
        else if (only_.empty() || std::count(only_.begin(), only_.end(), d) > 0) further.push_back(d);
      }
      const auto most = [&]()
      {
        std::vector<size_t> free;
        for (const Card& card : cards_) free.push_back(card.use ? card.free : 0);
        return mostFree(free, required);
      };
      int device = most();
      if (device >= 0) return device;

      const auto total = [this](const int d) { return devices_.cards_[d]->total > 0 ? devices_.cards_[d]->total : std::numeric_limits<size_t>::max(); };
      std::stable_sort(further.begin(), further.end(), [&](int a, int b) { return total(a) > total(b); });
      size_t found = 0, unused = 0;
      for (const bool lost : {false, true})
      {
        if (device >= 0) break;
        for (const int d : further)
        {
          Card& card = cards_[d];
          if (card.lost != lost || total(d) < required || (several ? unused >= most_ : total(d) <= found)) continue; // (no context for a device that cannot be the one)
          card.free = devices_.freeMemory(d);
          card.use = devices_.cards_[d]->use;
          card.lost = false;
          found = std::max(found, card.free);
          unused += idle(card.free, devices_.cards_[d]->total, required);
        }
        device = most();
      }
      for (int d = 0; d < int(cards_.size()); ++d)
      {
        if (d != device && !(several && idle(cards_[d].free, devices_.cards_[d]->total, required))) leave(d);
      }
      return device;
    }

    /// Not claimed any more: true if this destroyed its context
    bool leave(const int d)
    {
      if (!cards_[d].use) return false;
      cards_[d].use.reset();
      return devices_.cards_[d]->use.use_count() == 1 && devices_.destroy(d);
    }

    Devices& devices_;
    std::vector<Card> cards_; ///< (Devices::mutex_)
    const std::vector<int> only_;
    std::atomic<size_t> most_{std::numeric_limits<size_t>::max()}; ///< limit()
    std::shared_future<void> rest_; ///< chooseAhead(); its end is waited for before the rest goes
  };
}
