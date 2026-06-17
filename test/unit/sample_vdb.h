// Shared test helper: builds a small, fully-populated .vdb file on disk.
#ifndef VECTORDB_TEST_SAMPLE_VDB_H
#define VECTORDB_TEST_SAMPLE_VDB_H

#include <random>
#include <string>
#include <vector>

#include "bm25/bm25_index.h"
#include "hnsw/hnsw_index.h"
#include "storage/format.h"
#include "storage/vdb_writer.h"
#include "tokenizer/tokenizer.h"

namespace vdb {
namespace test {

constexpr uint32_t kSampleDim = 8;

inline std::vector<float> SampleVectors(uint32_t n, uint32_t dim) {
  std::mt19937 rng(2024);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(static_cast<size_t>(n) * dim);
  for (auto& x : v) x = nd(rng);
  return v;
}

// Doc i vector (matches what was indexed) for exact-match query tests.
inline std::vector<float> SampleVectorOf(uint32_t i, uint32_t n) {
  std::vector<float> all = SampleVectors(n, kSampleDim);
  return std::vector<float>(all.begin() + i * kSampleDim,
                            all.begin() + (i + 1) * kSampleDim);
}

inline std::string BuildSampleVdb(const std::string& path) {
  struct Doc {
    std::string text;
    uint8_t subject;
    uint8_t grade;
  };
  const std::vector<Doc> docs = {
      {"the cat sat on the mat", kSubjectMaths, 10},
      {"the quick brown fox jumps over the lazy dog", kSubjectScience, 8},
      {"photosynthesis converts light into energy", kSubjectScience, 8},
      {"the mitochondria is the powerhouse of the cell", kSubjectScience, 8},
      {"a cat and a dog are common pets", kSubjectEnglish, 9},
  };
  const uint32_t n = static_cast<uint32_t>(docs.size());
  std::vector<float> vectors = SampleVectors(n, kSampleDim);

  VdbWriter w(kSampleDim, kCosine);
  std::vector<std::string> texts;
  for (uint32_t i = 0; i < n; ++i) {
    VdbWriter::ChunkInput in;
    in.book_id = 1;
    in.subject = docs[i].subject;
    in.grade = docs[i].grade;
    in.language = kLangEn;
    in.chapter = 1;
    in.page = static_cast<uint16_t>(i + 1);
    in.token_count = 5;
    w.AddChunk(in, docs[i].text);
    texts.push_back(docs[i].text);
  }

  Tokenizer tok;
  BM25Index bm = BM25Index::Build(texts, tok);
  w.set_bm25_section(bm.Serialize());
  w.set_hnsw_section(
      HNSWIndex::BuildSerialized(vectors, n, kSampleDim, kCosine, 16, 200));
  w.Write(path);
  return path;
}

}  // namespace test
}  // namespace vdb

#endif  // VECTORDB_TEST_SAMPLE_VDB_H
