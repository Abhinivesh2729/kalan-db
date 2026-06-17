// Read-only, memory-mapped view over a .vdb file (PRD §4.3).
//
// open() validates magic/version, all section offsets against the file size,
// and (optionally) the xxHash64 checksum. A malformed or truncated file
// produces a VdbException — never a crash (PRD §11 corrupt-input tolerance).
#ifndef VECTORDB_STORAGE_VDB_FILE_H
#define VECTORDB_STORAGE_VDB_FILE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "storage/format.h"

namespace vdb {

// A contiguous byte region inside the mapped file.
struct ByteRegion {
  const uint8_t* data = nullptr;
  size_t size = 0;
};

class VdbFile {
 public:
  // Opens and validates the file. Throws VdbException on any problem.
  static std::unique_ptr<VdbFile> Open(const std::string& path,
                                       bool verify_checksum);

  ~VdbFile();

  VdbFile(const VdbFile&) = delete;
  VdbFile& operator=(const VdbFile&) = delete;

  const Header& header() const { return *header_; }
  uint32_t chunk_count() const { return header_->chunk_count; }
  uint32_t vector_dim() const { return header_->vector_dim; }
  uint64_t file_size() const { return size_; }

  // Metadata array (chunk_count records).
  const ChunkMeta* metadata() const {
    return reinterpret_cast<const ChunkMeta*>(base_ + header_->metadata_offset);
  }

  // Bounds-checked accessor; throws on out-of-range index.
  const ChunkMeta& chunk_meta(uint32_t index) const;

  // UTF-8 text for a chunk, validated to lie within the TEXT section.
  std::string_view chunk_text(uint32_t index) const;

  ByteRegion bm25_section() const {
    return {base_ + header_->bm25_offset,
            header_->hnsw_offset - header_->bm25_offset};
  }
  ByteRegion hnsw_section() const {
    return {base_ + header_->hnsw_offset,
            header_->checksum_offset - header_->hnsw_offset};
  }
  ByteRegion text_section() const {
    return {base_ + header_->text_offset,
            header_->bm25_offset - header_->text_offset};
  }

 private:
  VdbFile() = default;
  void Validate(bool verify_checksum) const;

  const uint8_t* base_ = nullptr;  // mmap base
  size_t size_ = 0;
  const Header* header_ = nullptr;
};

}  // namespace vdb

#endif  // VECTORDB_STORAGE_VDB_FILE_H
