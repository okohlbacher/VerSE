// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

#include "../../../../../openms/source/ANALYSIS/ID/GPU/DeviceClaim.h"

#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>

namespace OpenMS::VerSETest
{
  /// A GPU driver whose cards are not there: it counts the contexts that are made and destroyed
  struct FakeCards : Internal::GPU::DeviceDriver
  {
    struct Card
    {
      double total, free;   ///< GiB
      bool context = false; ///< the process has one (at the start: made by another part of it)
      bool hangs = false;   ///< the calls for its free memory and to destroy its context do not return before answer()
      bool fails = false;
      int asked = 0, made = 0, destroyed = 0;
    };

    explicit FakeCards(std::vector<Card> the_cards) : cards(std::move(the_cards)) {}

    size_t hideUnneeded(const Needed& needed) override
    {
      const size_t total = size_t(cards.at(0).total * double(size_t(1) << 30));
      needs = needed(total);
      return tells_before_start ? total : 0;
    }

    std::vector<size_t> totalMemory() override
    {
      std::unique_lock<std::mutex> lock(mutex);
      started = true;
      changed.wait(lock, [this]() { return !hangs_at_start; });
      std::vector<size_t> bytes;
      for (const Card& card : cards) { bytes.push_back(tells_total ? size_t(card.total * double(size_t(1) << 30)) : 0); }
      return bytes;
    }

    bool hasContext(int device) override
    {
      const std::lock_guard<std::mutex> lock(mutex);
      return cards[device].context;
    }

    size_t freeMemory(int device, size_t& total) override
    {
      std::unique_lock<std::mutex> lock(mutex);
      Card& card = cards[device];
      ++card.asked;
      changed.notify_all();
      changed.wait(lock, [&card]() { return !card.hangs; });
      if (card.fails) { return 0; }
      if (!card.context) { ++card.made; }
      card.context = true;
      total = size_t(card.total * double(size_t(1) << 30));
      return size_t(card.free * double(size_t(1) << 30));
    }

    void destroyContext(int device) override
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&]() { return !cards[device].hangs; });
      cards[device].context = false;
      ++cards[device].destroyed;
    }

    void answer()
    {
      {
        const std::lock_guard<std::mutex> lock(mutex);
        for (Card& card : cards) { card.hangs = false; }
        hangs_at_start = false;
      }
      changed.notify_all();
    }

    /// The contexts of each card: "made/destroyed ..."
    std::string contexts()
    {
      const std::lock_guard<std::mutex> lock(mutex);
      std::string text;
      for (const Card& card : cards) { text += (text.empty() ? "" : " ") + std::to_string(card.made) + '/' + std::to_string(card.destroyed); }
      return text;
    }

    std::mutex mutex;
    std::condition_variable changed;
    std::vector<Card> cards;
    bool tells_total = true; ///< the total memory without a context
    bool tells_before_start = false; ///< the total memory without a start of the driver
    size_t needs = size_t(-1); ///< the cards that the search needs, as told before the first call (none told: all)
    bool started = false;    ///< a search asked for the devices
    bool hangs_at_start = false; ///< the call for the devices does not return before answer()
  };
}
