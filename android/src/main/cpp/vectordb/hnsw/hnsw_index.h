// HNSW approximate nearest-neighbour index (PRD §3.1).
//
// Built offline; at runtime loaded zero-copy from the mmap'd .vdb HNSW section.
// The serialized layout is fully flat — vectors and adjacency lists are plain
// uint32/float arrays addressed by offsets, so graph traversal reads directly
// from mapped memory with no deserialization (PRD §3.1.2, §4.3).
//
// To keep a single search path, Build() constructs the graph and immediately
// serializes it; the in-memory and loaded objects both search over the flat
// byte image (owned buffer vs. mmap pointer).
#ifndef VECTORDB_HNSW_HNSW_INDEX_H
#define VECTORDB_HNSW_HNSW_INDEX_H

#include <cstdint>
#include <vector>

#include "common/bitset.h"
#include "storage/format.h"
#include "storage/vdb_file.h"

namespace vdb {

#pragma pack(push, 1)
// In-section header for the serialized HNSW graph (80 bytes). Offsets are
// relative to the start of the HNSW section.
struct HnswHeader {
  uint32_t magic;            // 0
  uint32_t dim;              // 4
  uint32_t node_count;       // 8
  uint8_t metric;            // 12
  uint8_t m;                 // 13  max neighbours (upper levels)
  uint8_t m0;                // 14  max neighbours (level 0)
  uint8_t reserved0;         // 15
  uint32_t ef_construction;  // 16
  uint32_t entry_point;      // 20
  uint32_t max_level;        // 24
  uint32_t reserved1;        // 28
  uint64_t vectors_off;      // 32  float32[node_count * dim]
  uint64_t node_level_off;   // 40  uint32[node_count]
  uint64_t upper_off_off;    // 48  uint32[node_count + 1] prefix offsets
  uint64_t upper_links_off;  // 56  uint32[...] upper-level adjacency
  uint64_t level0_off;       // 64  uint32[node_count * (m0 + 1)]
  uint64_t upper_links_len;  // 72  number of uint32 words in upper_links
};
#pragma pack(pop)
static_assert(sizeof(HnswHeader) == 80, "HnswHeader must be 80 bytes");

class HNSWIndex {
 public:
  // Builds the graph over `vectors` (row-major, each length `dim`) and returns
  // the serialized flat section bytes (also embeddable directly into the .vdb).
  static std::vector<uint8_t> BuildSerialized(
      const std::vector<float>& vectors, uint32_t node_count, uint32_t dim,
      DistanceMetric metric, int m = 16, int ef_construction = 200,
      uint32_t seed = 42);

  // Convenience: build and wrap in an owning index.
  static HNSWIndex Build(const std::vector<float>& vectors, uint32_t node_count,
                         uint32_t dim, DistanceMetric metric, int m = 16,
                         int ef_construction = 200);

  // Wraps an externally-owned (mmap'd) section. The bytes must outlive `this`.
  static HNSWIndex Load(const ByteRegion& region);

  // The serialized section bytes (only valid for an owning/built index).
  const std::vector<uint8_t>& bytes() const { return owned_; }

  uint32_t node_count() const { return header_->node_count; }
  uint32_t dim() const { return header_->dim; }

  // k-NN search. `query` has length dim. Returns up to top_k hits sorted by
  // ascending distance (closest first). `allowed` (if set) restricts results.
  std::vector<SearchHit> Search(const float* query, int top_k, int ef_search,
                                const Bitset* allowed = nullptr) const;

 private:
  void Bind(const uint8_t* base, size_t size);

  std::vector<uint8_t> owned_;  // non-empty for built/owning indexes
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  const HnswHeader* header_ = nullptr;
};

}  // namespace vdb

#endif  // VECTORDB_HNSW_HNSW_INDEX_H
