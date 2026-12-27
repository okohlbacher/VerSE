/*******************************************************************************
 Copyright 2006-2012 Lukas Käll <lukas.kall@scilifelab.se>

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

 http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.

 *******************************************************************************/

#include "PseudoRandom.h"

namespace OpenMS { namespace Internal { namespace Percolator {


uint64_t PseudoRandom::seed_ = 1u;
thread_local uint64_t PseudoRandom::threadSeed_ = 1u;  // OpenMS: threadState
thread_local bool PseudoRandom::threadOn_ = false;

// Park–Miller random number generator
// from wikipedia
unsigned long PseudoRandom::lcg_rand() {
  uint64_t& seed = state();  // OpenMS: threadState
  seed = (seed * 279470273u) % 4294967291u;
  return seed;
}

// Generates a random double between 0 and 1
double PseudoRandom::lcg_uniform_rand() {
  return (double)PseudoRandom::lcg_rand() / ((double)PseudoRandom::kRandMax + (double)1);
}

}}}  // namespace OpenMS::Internal::Percolator
