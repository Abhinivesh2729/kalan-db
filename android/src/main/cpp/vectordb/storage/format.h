// Binary .vdb file format definitions (PRD §3.3.1, §4).
//
// Layout: HEADER(64) -> METADATA -> TEXT -> BM25 -> HNSW -> CHECKSUM(8).
// All multi-byte integers are little-endian (ARM64 native).
#ifndef VECTORDB_STORAGE_FORMAT_H
#define VECTORDB_STORAGE_FORMAT_H

#include <cstdint>

namespace vdb {

// ASCII "VDBF" (0x56 0x44 0x42 0x46), read as a little-endian uint32.
constexpr uint32_t kMagic = 0x46424456u;  // 'F''B''D''V' in LE byte order
constexpr uint32_t kFormatVersion = 1u;
constexpr int kHeaderSize = 64;
constexpr int kChecksumSize = 8;

// Sections are padded so each starts on a 16-byte boundary — keeps float/SIMD
// reads from the mmap'd HNSW region naturally aligned.
constexpr uint64_t kSectionAlign = 16;

enum DistanceMetric : uint8_t {
  kCosine = 0,
  kDotProduct = 1,
  kL2 = 2,
};

// Header flag bits (PRD §4.2 `flags`).
enum HeaderFlags : uint8_t {
  kFlagEncrypted = 0x01,   // body is AES-256-GCM encrypted (M8)
  kFlagInt8Quant = 0x02,   // vectors stored int8-quantized (M8)
};

enum SubjectEnum : uint8_t {
  kSubjectEnglish = 0,
  kSubjectTamil = 1,
  kSubjectMaths = 2,
  kSubjectScience = 3,
  kSubjectSocial = 4,
  kSubjectOther = 255,
};

enum LanguageEnum : uint8_t {
  kLangEn = 0,
  kLangTa = 1,
  kLangBilingual = 2,
};

#pragma pack(push, 1)

// 64-byte file header. Offsets match PRD §4.2 exactly.
struct Header {
  uint32_t magic;            // 0
  uint32_t version;          // 4
  uint32_t chunk_count;      // 8
  uint32_t vector_dim;       // 12
  uint8_t distance_fn;       // 16
  uint8_t flags;             // 17
  uint8_t reserved[6];       // 18
  uint64_t metadata_offset;  // 24
  uint64_t text_offset;      // 32
  uint64_t bm25_offset;      // 40
  uint64_t hnsw_offset;      // 48
  uint64_t checksum_offset;  // 56
};

// Per-chunk metadata record (PRD §3.3.1). 20 bytes packed.
struct ChunkMeta {
  uint32_t chunk_id;      // unique id == row index in the PoC builder
  uint8_t book_id;        // 0-254 (255 reserved)
  uint8_t subject;        // SubjectEnum
  uint8_t grade;          // 1-12
  uint8_t language;       // LanguageEnum
  uint16_t chapter;       // chapter within book
  uint16_t page;          // page in original book
  uint16_t token_count;   // tokens in this chunk
  uint32_t text_offset;   // byte offset into the TEXT section
  uint16_t text_length;   // byte length of UTF-8 text
};

#pragma pack(pop)

static_assert(sizeof(Header) == kHeaderSize, "Header must be 64 bytes");
static_assert(sizeof(ChunkMeta) == 20, "ChunkMeta must be 20 bytes");

// A single ranked hit produced by HNSW or BM25 search.
struct SearchHit {
  uint32_t chunk_id;  // internal id (row index)
  float score;        // HNSW: distance (lower=closer). BM25: score (higher=better).
};

}  // namespace vdb

#endif  // VECTORDB_STORAGE_FORMAT_H
