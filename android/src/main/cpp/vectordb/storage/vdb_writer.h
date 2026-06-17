// Serializes chunks + index sections into a .vdb file (PRD §4, §6.7).
//
// This is the canonical writer the Python builder (M6) mirrors byte-for-byte.
// Used in tests to round-trip against VdbFile.
#ifndef VECTORDB_STORAGE_VDB_WRITER_H
#define VECTORDB_STORAGE_VDB_WRITER_H

#include <cstdint>
#include <string>
#include <vector>

#include "storage/format.h"

namespace vdb {

class VdbWriter {
 public:
  // Per-chunk metadata supplied by the caller. chunk_id, text_offset and
  // text_length are assigned by the writer.
  struct ChunkInput {
    uint8_t book_id = 0;
    uint8_t subject = kSubjectOther;
    uint8_t grade = 0;
    uint8_t language = kLangEn;
    uint16_t chapter = 0;
    uint16_t page = 0;
    uint16_t token_count = 0;
  };

  VdbWriter(uint32_t vector_dim, DistanceMetric metric)
      : vector_dim_(vector_dim), metric_(metric) {}

  // Appends a chunk; returns its assigned chunk id (== insertion index).
  uint32_t AddChunk(const ChunkInput& meta, const std::string& text);

  // Serialized index sections (from BM25Index/HNSWIndex serialize()). Optional.
  void set_bm25_section(std::vector<uint8_t> bytes) {
    bm25_ = std::move(bytes);
  }
  void set_hnsw_section(std::vector<uint8_t> bytes) {
    hnsw_ = std::move(bytes);
  }
  void set_flags(uint8_t flags) { flags_ = flags; }

  // Builds the full file image (header + sections + checksum trailer).
  std::vector<uint8_t> Build() const;

  // Builds and writes to disk. Throws VdbException on I/O failure.
  void Write(const std::string& path) const;

 private:
  uint32_t vector_dim_;
  DistanceMetric metric_;
  uint8_t flags_ = 0;
  std::vector<ChunkMeta> metas_;
  std::vector<uint8_t> text_blob_;
  std::vector<uint8_t> bm25_;
  std::vector<uint8_t> hnsw_;
};

}  // namespace vdb

#endif  // VECTORDB_STORAGE_VDB_WRITER_H
