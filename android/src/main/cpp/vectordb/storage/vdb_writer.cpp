#include "storage/vdb_writer.h"

#include <cstdio>
#include <cstring>

#include "common/errors.h"
#include "common/xxhash64.h"

namespace vdb {
namespace {

uint64_t AlignUp(uint64_t value, uint64_t align) {
  return (value + align - 1) / align * align;
}

}  // namespace

uint32_t VdbWriter::AddChunk(const ChunkInput& in, const std::string& text) {
  const uint32_t id = static_cast<uint32_t>(metas_.size());

  ChunkMeta m;
  std::memset(&m, 0, sizeof(m));
  m.chunk_id = id;
  m.book_id = in.book_id;
  m.subject = in.subject;
  m.grade = in.grade;
  m.language = in.language;
  m.chapter = in.chapter;
  m.page = in.page;
  m.token_count = in.token_count;
  m.text_offset = static_cast<uint32_t>(text_blob_.size());
  m.text_length = static_cast<uint16_t>(text.size());

  text_blob_.insert(text_blob_.end(), text.begin(), text.end());
  metas_.push_back(m);
  return id;
}

std::vector<uint8_t> VdbWriter::Build() const {
  const uint64_t meta_bytes =
      static_cast<uint64_t>(metas_.size()) * sizeof(ChunkMeta);

  // Section offsets, each 16-byte aligned (matches VdbFile expectations).
  const uint64_t metadata_offset = kHeaderSize;
  const uint64_t text_offset =
      AlignUp(metadata_offset + meta_bytes, kSectionAlign);
  const uint64_t bm25_offset =
      AlignUp(text_offset + text_blob_.size(), kSectionAlign);
  const uint64_t hnsw_offset =
      AlignUp(bm25_offset + bm25_.size(), kSectionAlign);
  const uint64_t checksum_offset =
      AlignUp(hnsw_offset + hnsw_.size(), kSectionAlign);
  const uint64_t file_size = checksum_offset + kChecksumSize;

  std::vector<uint8_t> buf(file_size, 0);

  Header h;
  std::memset(&h, 0, sizeof(h));
  h.magic = kMagic;
  h.version = kFormatVersion;
  h.chunk_count = static_cast<uint32_t>(metas_.size());
  h.vector_dim = vector_dim_;
  h.distance_fn = static_cast<uint8_t>(metric_);
  h.flags = flags_;
  h.metadata_offset = metadata_offset;
  h.text_offset = text_offset;
  h.bm25_offset = bm25_offset;
  h.hnsw_offset = hnsw_offset;
  h.checksum_offset = checksum_offset;
  std::memcpy(buf.data(), &h, sizeof(h));

  if (meta_bytes > 0) {
    std::memcpy(buf.data() + metadata_offset, metas_.data(), meta_bytes);
  }
  if (!text_blob_.empty()) {
    std::memcpy(buf.data() + text_offset, text_blob_.data(),
                text_blob_.size());
  }
  if (!bm25_.empty()) {
    std::memcpy(buf.data() + bm25_offset, bm25_.data(), bm25_.size());
  }
  if (!hnsw_.empty()) {
    std::memcpy(buf.data() + hnsw_offset, hnsw_.data(), hnsw_.size());
  }

  const uint64_t checksum = XXHash64(buf.data(), checksum_offset);
  std::memcpy(buf.data() + checksum_offset, &checksum, sizeof(checksum));
  return buf;
}

void VdbWriter::Write(const std::string& path) const {
  const std::vector<uint8_t> buf = Build();
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    throw VdbException(ErrorCode::kIoError, "cannot create file: " + path);
  }
  const size_t written = std::fwrite(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  if (written != buf.size()) {
    throw VdbException(ErrorCode::kIoError, "short write: " + path);
  }
}

}  // namespace vdb
