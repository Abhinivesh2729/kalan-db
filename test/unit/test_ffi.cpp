#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "ffi_bridge.h"
#include "sample_vdb.h"

using namespace vdb;
using namespace vdb::test;

TEST(Ffi, OpenSearchCloseRoundTrip) {
  const std::string path = BuildSampleVdb("ffi_rt.vdb");
  VDBConfig cfg{50, 1};
  VDB* db = vdb_open(path.c_str(), &cfg);
  ASSERT_NE(db, nullptr);
  ASSERT_EQ(vdb_is_open(db), 1) << vdb_last_error(db);

  VDBStats stats;
  vdb_stats(db, &stats);
  EXPECT_EQ(stats.chunk_count, 5u);
  EXPECT_EQ(stats.vector_dim, kSampleDim);

  // Keyword search.
  VDBResults* rs =
      vdb_search(db, nullptr, 0, "photosynthesis energy", 5, 1, 0.7f, nullptr);
  ASSERT_NE(rs, nullptr);
  ASSERT_GT(vdb_results_count(rs), 0);
  const VDBResult* top = vdb_results_get(rs, 0);
  ASSERT_NE(top, nullptr);
  EXPECT_EQ(top->chunk_id, 2u);
  EXPECT_NE(top->text, nullptr);
  EXPECT_EQ(std::string(top->text), "photosynthesis converts light into energy");
  vdb_results_free(rs);

  vdb_close(db);
}

TEST(Ffi, HybridAndVectorSearch) {
  const std::string path = BuildSampleVdb("ffi_hyb.vdb");
  VDB* db = vdb_open(path.c_str(), nullptr);
  ASSERT_EQ(vdb_is_open(db), 1);

  std::vector<float> q = SampleVectorOf(2, 5);
  // mode 2 = hybrid
  VDBResults* rs = vdb_search(db, q.data(), static_cast<int>(kSampleDim),
                              "photosynthesis energy", 5, 2, 0.7f, nullptr);
  ASSERT_NE(rs, nullptr);
  ASSERT_GT(vdb_results_count(rs), 0);
  EXPECT_EQ(vdb_results_get(rs, 0)->chunk_id, 2u);
  vdb_results_free(rs);
  vdb_close(db);
}

TEST(Ffi, FilterViaCApi) {
  const std::string path = BuildSampleVdb("ffi_filter.vdb");
  VDB* db = vdb_open(path.c_str(), nullptr);
  ASSERT_EQ(vdb_is_open(db), 1);

  std::vector<float> q = SampleVectorOf(0, 5);
  VDBFilter f;
  f.subject = kSubjectScience;
  f.grade = -1;
  f.chapter = -1;
  f.language = -1;
  f.book_ids = nullptr;
  f.book_ids_count = 0;

  VDBResults* rs =
      vdb_search(db, q.data(), kSampleDim, nullptr, 5, 0, 0.7f, &f);
  ASSERT_NE(rs, nullptr);
  ASSERT_GT(vdb_results_count(rs), 0);
  for (int i = 0; i < vdb_results_count(rs); ++i) {
    EXPECT_EQ(vdb_results_get(rs, i)->subject, kSubjectScience);
  }
  vdb_results_free(rs);
  vdb_close(db);
}

TEST(Ffi, GetChunkAndStats) {
  const std::string path = BuildSampleVdb("ffi_chunk.vdb");
  VDB* db = vdb_open(path.c_str(), nullptr);
  ASSERT_EQ(vdb_is_open(db), 1);

  VDBChunk chunk;
  ASSERT_EQ(vdb_get_chunk(db, 3, &chunk), 1);
  EXPECT_EQ(chunk.chunk_id, 3u);
  EXPECT_EQ(std::string(chunk.text),
            "the mitochondria is the powerhouse of the cell");
  EXPECT_EQ(chunk.subject, kSubjectScience);
  vdb_chunk_free(&chunk);

  EXPECT_EQ(vdb_get_chunk(db, 999, &chunk), 0);  // out of range
  vdb_close(db);
}

TEST(Ffi, OpenMissingFileReportsError) {
  VDB* db = vdb_open("/nonexistent/path/does_not_exist.vdb", nullptr);
  ASSERT_NE(db, nullptr);
  EXPECT_EQ(vdb_is_open(db), 0);
  EXPECT_NE(std::string(vdb_last_error(db)), "");
  vdb_close(db);
}
