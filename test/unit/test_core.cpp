#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "bm25/bm25_index.h"
#include "core.h"
#include "hnsw/hnsw_index.h"
#include "metadata/metadata_filter.h"
#include "storage/format.h"
#include "storage/vdb_writer.h"
#include "tokenizer/tokenizer.h"

using namespace vdb;

namespace {

constexpr uint32_t kDim = 8;

struct Doc {
  std::string text;
  uint8_t subject;
  uint8_t grade;
};

std::vector<Doc> Docs() {
  return {
      {"the cat sat on the mat", kSubjectMaths, 10},
      {"the quick brown fox jumps over the lazy dog", kSubjectScience, 8},
      {"photosynthesis converts light into energy", kSubjectScience, 8},
      {"the mitochondria is the powerhouse of the cell", kSubjectScience, 8},
      {"a cat and a dog are common pets", kSubjectEnglish, 9},
  };
}

// Deterministic distinct vectors, one per doc.
std::vector<float> MakeVectors(uint32_t n, uint32_t dim) {
  std::mt19937 rng(2024);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(static_cast<size_t>(n) * dim);
  for (auto& x : v) x = nd(rng);
  return v;
}

std::string BuildVdb(const std::string& path) {
  const std::vector<Doc> docs = Docs();
  const uint32_t n = static_cast<uint32_t>(docs.size());
  std::vector<float> vectors = MakeVectors(n, kDim);

  VdbWriter w(kDim, kCosine);
  std::vector<std::string> texts;
  for (uint32_t i = 0; i < n; ++i) {
    VdbWriter::ChunkInput in;
    in.book_id = 1;
    in.subject = docs[i].subject;
    in.grade = docs[i].grade;
    in.language = kLangEn;
    in.chapter = 1;
    in.page = static_cast<uint16_t>(i + 1);
    w.AddChunk(in, docs[i].text);
    texts.push_back(docs[i].text);
  }

  Tokenizer tok;
  BM25Index bm = BM25Index::Build(texts, tok);
  w.set_bm25_section(bm.Serialize());
  w.set_hnsw_section(
      HNSWIndex::BuildSerialized(vectors, n, kDim, kCosine, 16, 200));
  w.Write(path);
  return path;
}

std::vector<float> VectorOf(uint32_t i) {
  std::vector<float> all = MakeVectors(static_cast<uint32_t>(Docs().size()), kDim);
  return std::vector<float>(all.begin() + i * kDim,
                            all.begin() + (i + 1) * kDim);
}

}  // namespace

TEST(Core, KeywordOnly) {
  const std::string path = BuildVdb("core_kw.vdb");
  auto e = Engine::Open(path, {});
  const std::string q = "photosynthesis energy";
  auto r = e->Search(nullptr, 0, &q, 5, kModeKeywordOnly, 0.7f, nullptr);
  ASSERT_FALSE(r.empty());
  EXPECT_EQ(r.front().chunk_id, 2u);
  EXPECT_GT(r.front().bm25_score, 0.0f);
  EXPECT_FLOAT_EQ(r.front().vector_score, 0.0f);
}

TEST(Core, VectorOnly) {
  const std::string path = BuildVdb("core_vec.vdb");
  auto e = Engine::Open(path, {});
  std::vector<float> q = VectorOf(2);
  auto r = e->Search(q.data(), static_cast<int>(kDim), nullptr, 5,
                     kModeVectorOnly, 0.7f, nullptr);
  ASSERT_FALSE(r.empty());
  EXPECT_EQ(r.front().chunk_id, 2u);
  EXPECT_GT(r.front().vector_score, 0.99f);  // querying with the exact vector
}

TEST(Core, HybridFindsConsensusDoc) {
  const std::string path = BuildVdb("core_hyb.vdb");
  auto e = Engine::Open(path, {});
  std::vector<float> q = VectorOf(2);
  const std::string qt = "photosynthesis energy";
  auto r = e->Search(q.data(), static_cast<int>(kDim), &qt, 5, kModeHybrid,
                     0.7f, nullptr);
  ASSERT_FALSE(r.empty());
  EXPECT_EQ(r.front().chunk_id, 2u);  // top in both rankers -> top fused
  EXPECT_GT(r.front().score, 0.0f);
}

TEST(Core, HybridAlphaReducesToSingleRanker) {
  const std::string path = BuildVdb("core_alpha.vdb");
  auto e = Engine::Open(path, {});
  std::vector<float> q = VectorOf(0);
  const std::string qt = "mitochondria powerhouse cell";

  auto vec_only = e->Search(q.data(), kDim, nullptr, 5, kModeVectorOnly, 0, nullptr);
  auto kw_only = e->Search(nullptr, 0, &qt, 5, kModeKeywordOnly, 0, nullptr);

  // alpha=1 -> fused ranking driven purely by the vector ranker.
  auto a1 = e->Search(q.data(), kDim, &qt, 5, kModeHybrid, 1.0f, nullptr);
  // alpha=0 -> fused ranking driven purely by the keyword ranker.
  auto a0 = e->Search(q.data(), kDim, &qt, 5, kModeHybrid, 0.0f, nullptr);

  ASSERT_FALSE(vec_only.empty());
  ASSERT_FALSE(kw_only.empty());
  ASSERT_FALSE(a1.empty());
  ASSERT_FALSE(a0.empty());
  EXPECT_EQ(a1.front().chunk_id, vec_only.front().chunk_id);
  EXPECT_EQ(a0.front().chunk_id, kw_only.front().chunk_id);
}

TEST(Core, MetadataFilterRestrictsResults) {
  const std::string path = BuildVdb("core_filter.vdb");
  auto e = Engine::Open(path, {});
  std::vector<float> q = VectorOf(0);  // doc 0 is MATHS
  MetadataFilter f;
  f.subject = kSubjectScience;
  auto r = e->Search(q.data(), kDim, nullptr, 5, kModeVectorOnly, 0.7f, &f);
  ASSERT_FALSE(r.empty());
  for (const auto& row : r) {
    const ChunkMeta& m = e->file().chunk_meta(row.chunk_id);
    EXPECT_EQ(m.subject, kSubjectScience);
  }
}
