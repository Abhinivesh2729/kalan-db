#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "bm25/bm25_index.h"
#include "common/bitset.h"
#include "tokenizer/tokenizer.h"

using namespace vdb;

namespace {
std::vector<std::string> Corpus() {
  return {
      "the cat sat on the mat",                       // 0
      "the quick brown fox jumps over the lazy dog",  // 1
      "photosynthesis converts light into energy",    // 2
      "the mitochondria is the powerhouse of the cell",  // 3
      "a cat and a dog are common pets",              // 4
  };
}
}  // namespace

TEST(BM25, ExactMatchRanksFirst) {
  Tokenizer tok;
  BM25Index idx = BM25Index::Build(Corpus(), tok);
  auto hits = idx.Search("photosynthesis energy", tok, 5);
  ASSERT_FALSE(hits.empty());
  EXPECT_EQ(hits.front().chunk_id, 2u);  // doc 2 is the only match
}

TEST(BM25, RanksMultiMatchAboveSingle) {
  Tokenizer tok;
  BM25Index idx = BM25Index::Build(Corpus(), tok);
  // "cat" appears in docs 0 and 4; "dog" in 1 and 4. doc 4 has both.
  auto hits = idx.Search("cat dog", tok, 5);
  ASSERT_FALSE(hits.empty());
  EXPECT_EQ(hits.front().chunk_id, 4u);
}

TEST(BM25, StopwordOnlyQueryReturnsNothing) {
  Tokenizer tok;
  BM25Index idx = BM25Index::Build(Corpus(), tok);
  auto hits = idx.Search("the of is", tok, 5);
  EXPECT_TRUE(hits.empty());
}

TEST(BM25, PreFilterExcludesDisallowed) {
  Tokenizer tok;
  BM25Index idx = BM25Index::Build(Corpus(), tok);
  Bitset allowed(5, false);
  allowed.set(0);  // only doc 0 eligible
  auto hits = idx.Search("cat", tok, 5, &allowed);
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_EQ(hits.front().chunk_id, 0u);
}

TEST(BM25, SerializeRoundTrip) {
  Tokenizer tok;
  BM25Index idx = BM25Index::Build(Corpus(), tok);
  std::vector<uint8_t> bytes = idx.Serialize();

  ByteRegion region{bytes.data(), bytes.size()};
  BM25Index loaded = BM25Index::Load(region);
  EXPECT_EQ(loaded.doc_count(), idx.doc_count());
  EXPECT_EQ(loaded.term_count(), idx.term_count());

  auto a = idx.Search("cat dog", tok, 5);
  auto b = loaded.Search("cat dog", tok, 5);
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].chunk_id, b[i].chunk_id);
    EXPECT_FLOAT_EQ(a[i].score, b[i].score);
  }
}
