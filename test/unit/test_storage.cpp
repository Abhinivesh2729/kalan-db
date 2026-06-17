#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/errors.h"
#include "storage/format.h"
#include "storage/vdb_file.h"
#include "storage/vdb_writer.h"

using namespace vdb;

namespace {

// Writes raw bytes to a path (tests run from /data/local/tmp on device).
void WriteBytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), f), bytes.size());
  std::fclose(f);
}

// Builds a small, valid .vdb image with 3 chunks and dummy index sections.
std::vector<uint8_t> BuildSample() {
  VdbWriter w(384, kCosine);
  VdbWriter::ChunkInput a;
  a.book_id = 1;
  a.subject = kSubjectMaths;
  a.grade = 10;
  a.language = kLangEn;
  a.chapter = 2;
  a.page = 17;
  a.token_count = 42;
  w.AddChunk(a, "photosynthesis converts light into chemical energy");

  VdbWriter::ChunkInput b;
  b.book_id = 1;
  b.subject = kSubjectScience;
  b.grade = 8;
  w.AddChunk(b, "the mitochondria is the powerhouse of the cell");

  VdbWriter::ChunkInput c;
  c.book_id = 2;
  c.subject = kSubjectEnglish;
  w.AddChunk(c, "");  // empty text is legal

  w.set_bm25_section({0xAA, 0xBB, 0xCC, 0xDD, 0xEE});
  w.set_hnsw_section({0x01, 0x02, 0x03});
  return w.Build();
}

}  // namespace

TEST(Storage, RoundTrip) {
  const std::string path = "vdb_roundtrip.vdb";
  WriteBytes(path, BuildSample());

  auto db = VdbFile::Open(path, /*verify_checksum=*/true);
  EXPECT_EQ(db->chunk_count(), 3u);
  EXPECT_EQ(db->vector_dim(), 384u);
  EXPECT_EQ(db->header().distance_fn, kCosine);

  const ChunkMeta& m0 = db->chunk_meta(0);
  EXPECT_EQ(m0.chunk_id, 0u);
  EXPECT_EQ(m0.book_id, 1u);
  EXPECT_EQ(m0.subject, kSubjectMaths);
  EXPECT_EQ(m0.grade, 10u);
  EXPECT_EQ(m0.chapter, 2u);
  EXPECT_EQ(m0.page, 17u);
  EXPECT_EQ(m0.token_count, 42u);

  EXPECT_EQ(db->chunk_text(0),
            "photosynthesis converts light into chemical energy");
  EXPECT_EQ(db->chunk_text(1), "the mitochondria is the powerhouse of the cell");
  EXPECT_EQ(db->chunk_text(2), "");

  const ByteRegion bm25 = db->bm25_section();
  ASSERT_GE(bm25.size, 5u);
  EXPECT_EQ(bm25.data[0], 0xAA);
  const ByteRegion hnsw = db->hnsw_section();
  ASSERT_GE(hnsw.size, 3u);
  EXPECT_EQ(hnsw.data[2], 0x03);
}

TEST(Storage, OutOfRangeChunkThrows) {
  const std::string path = "vdb_oor.vdb";
  WriteBytes(path, BuildSample());
  auto db = VdbFile::Open(path, true);
  EXPECT_THROW(db->chunk_meta(99), VdbException);
}

TEST(Storage, CorruptChecksumDetected) {
  const std::string path = "vdb_corrupt.vdb";
  std::vector<uint8_t> img = BuildSample();
  img[kHeaderSize + 1] ^= 0xFF;  // flip a byte in the metadata section
  WriteBytes(path, img);

  // verify=true -> clean exception (no crash).
  try {
    VdbFile::Open(path, true);
    FAIL() << "expected VdbException";
  } catch (const VdbException& e) {
    EXPECT_EQ(e.code(), ErrorCode::kCorrupt);
  }
  // verify=false -> opens without error.
  EXPECT_NO_THROW(VdbFile::Open(path, false));
}

TEST(Storage, BadMagicRejected) {
  const std::string path = "vdb_magic.vdb";
  std::vector<uint8_t> img = BuildSample();
  img[0] ^= 0xFF;  // corrupt magic
  WriteBytes(path, img);
  try {
    VdbFile::Open(path, false);
    FAIL() << "expected VdbException";
  } catch (const VdbException& e) {
    EXPECT_EQ(e.code(), ErrorCode::kBadMagic);
  }
}

TEST(Storage, TruncatedFileRejected) {
  const std::string path = "vdb_trunc.vdb";
  std::vector<uint8_t> img = BuildSample();
  img.resize(40);  // smaller than header+checksum
  WriteBytes(path, img);
  EXPECT_THROW(VdbFile::Open(path, false), VdbException);
}

TEST(Storage, BogusOffsetRejected) {
  const std::string path = "vdb_offset.vdb";
  std::vector<uint8_t> img = BuildSample();
  // Corrupt text_offset (header byte 32) to a huge value.
  Header h;
  std::memcpy(&h, img.data(), sizeof(h));
  h.text_offset = 0xFFFFFFFFu;
  std::memcpy(img.data(), &h, sizeof(h));
  WriteBytes(path, img);
  try {
    VdbFile::Open(path, false);
    FAIL() << "expected VdbException";
  } catch (const VdbException& e) {
    EXPECT_EQ(e.code(), ErrorCode::kOutOfBounds);
  }
}
