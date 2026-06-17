#include "core.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <thread>
#include <unordered_map>

#include "common/errors.h"

namespace vdb {
namespace {

// Converts an HNSW distance to a similarity score in a comparable range.
float DistanceToSimilarity(uint8_t distance_fn, float dist) {
  switch (distance_fn) {
    case kCosine: {
      const float sim = 1.0f - dist;
      return std::max(0.0f, std::min(1.0f, sim));
    }
    case kDotProduct:
      return -dist;  // dist = -dot
    case kL2:
    default:
      return 1.0f / (1.0f + dist);
  }
}

int FusionPoolSize(int top_k) { return std::max(top_k, 50); }

}  // namespace

std::unique_ptr<Engine> Engine::Open(const std::string& path,
                                     const EngineConfig& config) {
  std::unique_ptr<Engine> e(new Engine());
  e->config_ = config;
  e->file_ = VdbFile::Open(path, config.verify_checksum);
  e->bm25_ = BM25Index::Load(e->file_->bm25_section());
  e->hnsw_ = HNSWIndex::Load(e->file_->hnsw_section());
  return e;
}

std::vector<ResultRow> Engine::Search(const float* query_vector, int vec_dim,
                                      const std::string* query_text, int top_k,
                                      SearchMode mode, float alpha,
                                      const MetadataFilter* filter) const {
  std::vector<ResultRow> out;
  if (top_k <= 0) return out;

  // Pre-filter allow-list (nullptr = no filter, faster traversal).
  Bitset allow_storage;
  const Bitset* allowed = nullptr;
  if (filter != nullptr && !filter->IsEmpty()) {
    allow_storage = BuildAllowList(*file_, *filter);
    allowed = &allow_storage;
  }

  const bool has_vec = query_vector != nullptr && vec_dim > 0;
  const bool has_text = query_text != nullptr && !query_text->empty();

  // Degrade hybrid to whichever input is available.
  if (mode == kModeHybrid && !has_text) mode = kModeVectorOnly;
  if (mode == kModeHybrid && !has_vec) mode = kModeKeywordOnly;

  if (mode == kModeVectorOnly && !has_vec) return out;
  if (mode == kModeKeywordOnly && !has_text) return out;

  if (has_vec &&
      static_cast<uint32_t>(vec_dim) != file_->header().vector_dim) {
    throw VdbException(ErrorCode::kInvalidArgument,
                       "query vector dimension mismatch");
  }

  const uint8_t distance_fn = file_->header().distance_fn;
  const int pool = FusionPoolSize(top_k);

  std::vector<SearchHit> vhits;
  std::vector<SearchHit> bhits;

  auto run_vector = [&]() {
    vhits = hnsw_.Search(query_vector, pool, config_.ef_search, allowed);
  };
  auto run_bm25 = [&]() {
    bhits = bm25_.Search(*query_text, tokenizer_, pool, allowed);
  };

  if (mode == kModeHybrid) {
    // Run the two searches in parallel (PRD §3.4). The vector search runs on a
    // worker thread; capture any exception and rethrow on the main thread.
    std::exception_ptr worker_err;
    std::thread worker([&]() {
      try {
        run_vector();
      } catch (...) {
        worker_err = std::current_exception();
      }
    });
    run_bm25();
    worker.join();
    if (worker_err) std::rethrow_exception(worker_err);
  } else if (mode == kModeVectorOnly) {
    run_vector();
  } else {
    run_bm25();
  }

  if (mode == kModeVectorOnly) {
    const size_t k = std::min(static_cast<size_t>(top_k), vhits.size());
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) {
      const float sim = DistanceToSimilarity(distance_fn, vhits[i].score);
      out.push_back({vhits[i].chunk_id, sim, sim, 0.0f});
    }
    return out;
  }

  if (mode == kModeKeywordOnly) {
    const size_t k = std::min(static_cast<size_t>(top_k), bhits.size());
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) {
      out.push_back(
          {bhits[i].chunk_id, bhits[i].score, 0.0f, bhits[i].score});
    }
    return out;
  }

  // Hybrid: Reciprocal Rank Fusion.
  // fused = alpha/(k+rank_vec) + (1-alpha)/(k+rank_bm25)  (PRD §3.4.1)
  struct Acc {
    float vector_score = 0.0f;
    float bm25_score = 0.0f;
    float fused = 0.0f;
  };
  std::unordered_map<uint32_t, Acc> acc;

  for (size_t i = 0; i < vhits.size(); ++i) {
    const int rank = static_cast<int>(i) + 1;
    Acc& a = acc[vhits[i].chunk_id];
    a.fused += alpha * (1.0f / (kRrfK + static_cast<float>(rank)));
    a.vector_score = DistanceToSimilarity(distance_fn, vhits[i].score);
  }
  for (size_t i = 0; i < bhits.size(); ++i) {
    const int rank = static_cast<int>(i) + 1;
    Acc& a = acc[bhits[i].chunk_id];
    a.fused += (1.0f - alpha) * (1.0f / (kRrfK + static_cast<float>(rank)));
    a.bm25_score = bhits[i].score;
  }

  out.reserve(acc.size());
  for (const auto& kv : acc) {
    out.push_back(
        {kv.first, kv.second.fused, kv.second.vector_score, kv.second.bm25_score});
  }
  const size_t k = std::min(static_cast<size_t>(top_k), out.size());
  std::partial_sort(
      out.begin(), out.begin() + k, out.end(),
      [](const ResultRow& a, const ResultRow& b) { return a.score > b.score; });
  out.resize(k);
  return out;
}

}  // namespace vdb
