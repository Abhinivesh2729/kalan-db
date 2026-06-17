// VectorDB core engine (PRD §2, §3.4). Owns the mmap'd file plus the loaded
// HNSW and BM25 indexes, and implements vector / keyword / hybrid search with
// metadata pre-filtering and RRF fusion.
#ifndef VECTORDB_CORE_H
#define VECTORDB_CORE_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bm25/bm25_index.h"
#include "hnsw/hnsw_index.h"
#include "metadata/metadata_filter.h"
#include "storage/vdb_file.h"
#include "tokenizer/tokenizer.h"

namespace vdb {

enum SearchMode : int {
  kModeVectorOnly = 0,
  kModeKeywordOnly = 1,
  kModeHybrid = 2,
};

struct EngineConfig {
  int ef_search = 50;
  bool verify_checksum = true;
};

// One fused/ranked search result.
struct ResultRow {
  uint32_t chunk_id;
  float score;         // ranking score (fused for hybrid; raw for single mode)
  float vector_score;  // cosine similarity in [0,1]; 0 if not from vector
  float bm25_score;    // raw BM25 score; 0 if not from keyword
};

class Engine {
 public:
  static std::unique_ptr<Engine> Open(const std::string& path,
                                      const EngineConfig& config);

  // RRF reciprocal-rank constant (PRD §3.4.1).
  static constexpr float kRrfK = 60.0f;

  std::vector<ResultRow> Search(const float* query_vector, int vec_dim,
                                const std::string* query_text, int top_k,
                                SearchMode mode, float alpha,
                                const MetadataFilter* filter) const;

  const VdbFile& file() const { return *file_; }

 private:
  Engine() = default;

  std::unique_ptr<VdbFile> file_;
  HNSWIndex hnsw_;
  BM25Index bm25_;
  Tokenizer tokenizer_;
  EngineConfig config_;
};

}  // namespace vdb

#endif  // VECTORDB_CORE_H
