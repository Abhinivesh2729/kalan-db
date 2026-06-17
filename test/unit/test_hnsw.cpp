#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_set>
#include <vector>

#include "common/bitset.h"
#include "hnsw/hnsw_index.h"
#include "storage/format.h"

using namespace vdb;

namespace {

constexpr uint32_t kN = 1000;
constexpr uint32_t kDim = 32;

std::vector<float> MakeVectors(uint32_t n, uint32_t dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(static_cast<size_t>(n) * dim);
  for (auto& x : v) x = nd(rng);
  return v;
}

void Normalize(std::vector<float>& v, uint32_t dim) {
  for (size_t i = 0; i + dim <= v.size(); i += dim) {
    float norm = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) norm += v[i + d] * v[i + d];
    norm = std::sqrt(norm);
    if (norm > 0)
      for (uint32_t d = 0; d < dim; ++d) v[i + d] /= norm;
  }
}

// Brute-force top-k by cosine distance over normalized vectors.
std::vector<uint32_t> BruteForce(const std::vector<float>& norm, uint32_t n,
                                 uint32_t dim, const float* q, int k,
                                 const Bitset* allowed = nullptr) {
  std::vector<std::pair<float, uint32_t>> scored;
  for (uint32_t i = 0; i < n; ++i) {
    if (allowed && !allowed->test(i)) continue;
    float dot = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) dot += q[d] * norm[i * dim + d];
    scored.push_back({1.0f - dot, i});
  }
  std::sort(scored.begin(), scored.end());
  std::vector<uint32_t> out;
  for (int i = 0; i < k && i < static_cast<int>(scored.size()); ++i)
    out.push_back(scored[i].second);
  return out;
}

}  // namespace

TEST(HNSW, RecallVsBruteForce) {
  std::vector<float> raw = MakeVectors(kN, kDim, 7);
  HNSWIndex idx = HNSWIndex::Build(raw, kN, kDim, kCosine, 16, 200);

  // Normalized copy for the brute-force oracle (query is normalized too).
  std::vector<float> norm = raw;
  Normalize(norm, kDim);

  std::vector<float> queries = MakeVectors(20, kDim, 99);
  Normalize(queries, kDim);

  int hits = 0, total = 0;
  const int k = 10;
  for (int qi = 0; qi < 20; ++qi) {
    const float* q = queries.data() + qi * kDim;
    auto truth = BruteForce(norm, kN, kDim, q, k);
    auto got = idx.Search(q, k, 64);
    ASSERT_FALSE(got.empty());
    std::unordered_set<uint32_t> truth_set(truth.begin(), truth.end());
    for (const auto& h : got)
      if (truth_set.count(h.chunk_id)) ++hits;
    total += static_cast<int>(truth.size());
    // Closest result should match the true nearest neighbour.
    EXPECT_EQ(got.front().chunk_id, truth.front());
  }
  const double recall = static_cast<double>(hits) / total;
  EXPECT_GT(recall, 0.90) << "recall@10 = " << recall;
}

TEST(HNSW, LoadFromBytesMatchesBuilt) {
  std::vector<float> raw = MakeVectors(kN, kDim, 7);
  HNSWIndex built = HNSWIndex::Build(raw, kN, kDim, kCosine, 16, 200);
  const std::vector<uint8_t>& bytes = built.bytes();

  ByteRegion region{bytes.data(), bytes.size()};
  HNSWIndex loaded = HNSWIndex::Load(region);

  std::vector<float> q = MakeVectors(1, kDim, 1234);
  Normalize(q, kDim);
  auto a = built.Search(q.data(), 10, 64);
  auto b = loaded.Search(q.data(), 10, 64);
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].chunk_id, b[i].chunk_id);
    EXPECT_FLOAT_EQ(a[i].score, b[i].score);
  }
}

TEST(HNSW, PreFilterRestrictsResults) {
  std::vector<float> raw = MakeVectors(kN, kDim, 7);
  HNSWIndex idx = HNSWIndex::Build(raw, kN, kDim, kCosine, 16, 200);
  std::vector<float> norm = raw;
  Normalize(norm, kDim);

  Bitset allowed(kN, false);
  for (uint32_t i = 0; i < kN; i += 2) allowed.set(i);  // even ids only

  std::vector<float> q = MakeVectors(1, kDim, 555);
  Normalize(q, kDim);
  auto got = idx.Search(q.data(), 10, 128, &allowed);
  ASSERT_FALSE(got.empty());
  for (const auto& h : got) EXPECT_EQ(h.chunk_id % 2, 0u);

  // Top eligible neighbour should equal brute-force restricted top-1.
  auto truth = BruteForce(norm, kN, kDim, q.data(), 10, &allowed);
  EXPECT_EQ(got.front().chunk_id, truth.front());
}
