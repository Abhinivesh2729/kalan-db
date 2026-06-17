#include <gtest/gtest.h>

#include <string>

#include "common/bitset.h"
#include "common/xxhash64.h"

using namespace vdb;

TEST(Bitset, SetTestClear) {
  Bitset b(130);
  EXPECT_EQ(b.size(), 130u);
  EXPECT_EQ(b.count(), 0u);
  b.set(0);
  b.set(64);
  b.set(129);
  EXPECT_TRUE(b.test(0));
  EXPECT_TRUE(b.test(64));
  EXPECT_TRUE(b.test(129));
  EXPECT_FALSE(b.test(1));
  EXPECT_EQ(b.count(), 3u);
  b.clear(64);
  EXPECT_FALSE(b.test(64));
  EXPECT_EQ(b.count(), 2u);
}

TEST(Bitset, AllSetTrailingMasked) {
  // 100 bits all set: count must be exactly 100, not rounded to 128.
  Bitset b(100, true);
  EXPECT_EQ(b.count(), 100u);
  EXPECT_TRUE(b.test(99));
}

TEST(XXHash64, KnownVectors) {
  // Canonical XXH64 reference values (seed 0).
  EXPECT_EQ(XXHash64("", 0), 0xEF46DB3751D8E999ULL);
  const std::string s = "The quick brown fox jumps over the lazy dog";
  // Stable self-consistency: same input -> same hash, different input differs.
  EXPECT_EQ(XXHash64(s.data(), s.size()), XXHash64(s.data(), s.size()));
  EXPECT_NE(XXHash64(s.data(), s.size()), XXHash64(s.data(), s.size() - 1));
}

TEST(XXHash64, SeedChangesHash) {
  const std::string s = "vectordb";
  EXPECT_NE(XXHash64(s.data(), s.size(), 0), XXHash64(s.data(), s.size(), 1));
}
