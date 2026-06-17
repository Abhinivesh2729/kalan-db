// BM25 inverted index over chunk texts (PRD §3.2).
//
// Built offline (in C++, driven by the builder) and serialized into the .vdb
// BM25 section. At query time the serialized bytes are parsed into in-memory
// postings (the perf-critical zero-copy path is HNSW; BM25 parse-on-load is
// fast enough for the PoC scale and keeps the code simple).
#ifndef VECTORDB_BM25_BM25_INDEX_H
#define VECTORDB_BM25_BM25_INDEX_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/bitset.h"
#include "storage/format.h"
#include "storage/vdb_file.h"
#include "tokenizer/tokenizer.h"

namespace vdb {

class BM25Index {
 public:
  struct Posting {
    uint32_t doc_id;
    uint32_t tf;
  };

  // Build over UTF-8 texts (one per chunk, indexed by position).
  static BM25Index Build(const std::vector<std::string>& texts,
                         const Tokenizer& tok, float k1 = 1.2f,
                         float b = 0.75f);

  // Parse a serialized BM25 section (from the mmap'd .vdb).
  static BM25Index Load(const ByteRegion& region);

  std::vector<uint8_t> Serialize() const;

  // Score `query` (UTF-8) and return up to top_k hits, highest score first.
  // `allowed` (if non-null) restricts results to set bits (pre-filter).
  std::vector<SearchHit> Search(const std::string& query, const Tokenizer& tok,
                                int top_k,
                                const Bitset* allowed = nullptr) const;

  uint32_t doc_count() const { return n_docs_; }
  size_t term_count() const { return postings_.size(); }

 private:
  float k1_ = 1.2f;
  float b_ = 0.75f;
  float avgdl_ = 0.0f;
  uint32_t n_docs_ = 0;
  std::vector<uint32_t> doc_len_;
  std::unordered_map<std::string, std::vector<Posting>> postings_;
};

}  // namespace vdb

#endif  // VECTORDB_BM25_BM25_INDEX_H
