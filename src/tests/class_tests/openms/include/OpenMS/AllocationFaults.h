// Copyright (c) 2002-present, OpenMS Inc. -- EKU Tuebingen, ETH Zurich, and FU Berlin
// SPDX-License-Identifier: BSD-3-Clause
//
// --------------------------------------------------------------------------
// $Maintainer: Oliver Kohlbacher $
// $Authors: Oliver Kohlbacher $
// --------------------------------------------------------------------------

#pragma once

// Replaces operator new of the test that includes this in its source file, so that allocations can fail

#include <OpenMS/CONCEPT/ClassTest.h>
#include <OpenMS/CONCEPT/Types.h>

#include <atomic>
#include <cstdlib>
#include <functional>
#include <ios>
#include <new>
#ifdef _OPENMP
  #include <omp.h>
#endif

#if defined(_OPENMP) && !defined(_WIN32)
// Fault injection for the section on allocation failures: region_countdown n > 0 lets the n-th allocation from now on
// that a thread makes inside an OpenMP region throw std::bad_alloc. Where the replacement does not receive the
// allocations of libOpenMS, nothing fails and the section is skipped.
namespace AllocFault
{
  std::atomic<long> region_countdown{0};

  /// The allocations that failed in @p call, each time after @p before. An exception that leaves an OpenMP region ends the program: every
  /// allocation that a call makes inside one fails once. Where none fails, the call has to be @p complete
  inline OpenMS::Size failEach(const std::function<void()>& before, const std::function<void()>& call, const std::function<bool()>& complete)
  {
    OpenMS::Size failed = 0;
    bool fired = true;
    for (long n = 1; fired; ++n)
    {
      before();
      region_countdown = n;
      bool thrown = false;
      try
      {
        call();
      }
      catch (const std::bad_alloc&)
      {
        thrown = true;
      }
      catch (const std::ios_base::failure&) // (libc++: the buffer of AASequence::toString() could not grow)
      {
        thrown = true;
      }
      fired = region_countdown.exchange(0) <= 0;
      failed += thrown;
      if (!thrown && !complete()) { TEST_TRUE(complete()) } // (a buffer it can do without)
    }
    return failed;
  }
}
void* operator new(std::size_t size)
{
  if (AllocFault::region_countdown.load(std::memory_order_relaxed) > 0 && omp_in_parallel() && --AllocFault::region_countdown == 0) throw std::bad_alloc();
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
// (the address sanitizer has its own ones, which do not belong to the operator delete below)
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return std::malloc(size == 0 ? 1 : size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return std::malloc(size == 0 ? 1 : size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif
