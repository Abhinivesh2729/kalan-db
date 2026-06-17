#include "storage/vdb_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

#include "common/errors.h"
#include "common/xxhash64.h"

namespace vdb {

std::unique_ptr<VdbFile> VdbFile::Open(const std::string& path,
                                       bool verify_checksum) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw VdbException(ErrorCode::kIoError, "cannot open file: " + path);
  }

  struct stat st;
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw VdbException(ErrorCode::kIoError, "fstat failed: " + path);
  }
  const size_t size = static_cast<size_t>(st.st_size);

  // Must at least hold a header + checksum trailer.
  if (size < static_cast<size_t>(kHeaderSize + kChecksumSize)) {
    ::close(fd);
    throw VdbException(ErrorCode::kCorrupt, "file too small to be a .vdb");
  }

  void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // mapping survives the fd being closed
  if (addr == MAP_FAILED) {
    throw VdbException(ErrorCode::kIoError, "mmap failed: " + path);
  }

  std::unique_ptr<VdbFile> file(new VdbFile());
  file->base_ = static_cast<const uint8_t*>(addr);
  file->size_ = size;
  file->header_ = reinterpret_cast<const Header*>(file->base_);

  try {
    file->Validate(verify_checksum);
  } catch (...) {
    // Validate failed — file destructor unmaps; rethrow the original error.
    throw;
  }
  return file;
}

VdbFile::~VdbFile() {
  if (base_ != nullptr) {
    ::munmap(const_cast<uint8_t*>(base_), size_);
  }
}

void VdbFile::Validate(bool verify_checksum) const {
  const Header& h = *header_;

  if (h.magic != kMagic) {
    throw VdbException(ErrorCode::kBadMagic, "bad magic; not a .vdb file");
  }
  if (h.version != kFormatVersion) {
    throw VdbException(ErrorCode::kUnsupportedVersion,
                       "unsupported .vdb version");
  }

  // Sections must be ordered and lie fully within the file. The checksum
  // trailer is the last 8 bytes.
  const uint64_t expected_checksum_off = size_ - kChecksumSize;
  if (h.metadata_offset != kHeaderSize ||
      h.text_offset < h.metadata_offset || h.bm25_offset < h.text_offset ||
      h.hnsw_offset < h.bm25_offset || h.checksum_offset < h.hnsw_offset ||
      h.checksum_offset != expected_checksum_off) {
    throw VdbException(ErrorCode::kOutOfBounds, "section offsets invalid");
  }

  // Metadata array must fit between metadata_offset and text_offset.
  const uint64_t meta_bytes =
      static_cast<uint64_t>(h.chunk_count) * sizeof(ChunkMeta);
  if (h.metadata_offset + meta_bytes > h.text_offset) {
    throw VdbException(ErrorCode::kOutOfBounds, "metadata section overflow");
  }

  if (verify_checksum) {
    uint64_t stored;
    std::memcpy(&stored, base_ + h.checksum_offset, sizeof(stored));
    const uint64_t actual = XXHash64(base_, h.checksum_offset);
    if (stored != actual) {
      throw VdbException(ErrorCode::kCorrupt, "checksum mismatch");
    }
  }
}

const ChunkMeta& VdbFile::chunk_meta(uint32_t index) const {
  if (index >= header_->chunk_count) {
    throw VdbException(ErrorCode::kNotFound, "chunk index out of range");
  }
  return metadata()[index];
}

std::string_view VdbFile::chunk_text(uint32_t index) const {
  const ChunkMeta& m = chunk_meta(index);
  const ByteRegion text = text_section();
  if (static_cast<uint64_t>(m.text_offset) + m.text_length > text.size) {
    throw VdbException(ErrorCode::kOutOfBounds, "chunk text out of range");
  }
  return std::string_view(
      reinterpret_cast<const char*>(text.data + m.text_offset), m.text_length);
}

}  // namespace vdb
