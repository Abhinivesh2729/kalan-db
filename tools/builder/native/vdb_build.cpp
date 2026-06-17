// vdb_build — host tool that turns a binary intermediate (.vdbin, produced by
// the Python pipeline) into a final .vdb file. Building the BM25 + HNSW indexes
// here (not in Python) guarantees the exact same C++ tokenizer / serializer is
// used at build time and query time (PRD §6).
//
// .vdbin layout (little-endian):
//   char[4] "VDBI"; u32 version; u32 chunk_count; u32 dim; u8 metric; u8[3] pad
//   per chunk: u8 book_id,subject,grade,language; u16 chapter,page,token_count;
//              u32 text_len; bytes text
//   then: float32[chunk_count * dim] vectors
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "bm25/bm25_index.h"
#include "hnsw/hnsw_index.h"
#include "storage/format.h"
#include "storage/vdb_file.h"
#include "storage/vdb_writer.h"
#include "tokenizer/tokenizer.h"

using namespace vdb;

namespace {

struct In {
  const uint8_t* p;
  const uint8_t* end;

  template <typename T>
  T Pod() {
    if (p + sizeof(T) > end) throw std::runtime_error("intermediate truncated");
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  std::string Str(uint32_t n) {
    if (p + n > end) throw std::runtime_error("intermediate text truncated");
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
  }
};

std::vector<uint8_t> ReadFile(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (sz > 0 && std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    std::fclose(f);
    throw std::runtime_error("short read " + path);
  }
  std::fclose(f);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  std::string input, output;
  int m = 16, ef_construction = 200;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--input") input = next();
    else if (a == "--output") output = next();
    else if (a == "--M") m = std::stoi(next());
    else if (a == "--ef-construction") ef_construction = std::stoi(next());
  }
  if (input.empty() || output.empty()) {
    std::fprintf(stderr,
                 "usage: vdb_build --input <file.vdbin> --output <file.vdb> "
                 "[--M 16] [--ef-construction 200]\n");
    return 2;
  }

  try {
    const std::vector<uint8_t> raw = ReadFile(input);
    In in{raw.data(), raw.data() + raw.size()};

    char magic[4];
    std::memcpy(magic, in.p, 4);
    in.p += 4;
    if (std::memcmp(magic, "VDBI", 4) != 0)
      throw std::runtime_error("bad intermediate magic");
    const uint32_t version = in.Pod<uint32_t>();
    if (version != 1) throw std::runtime_error("unsupported intermediate version");
    const uint32_t chunk_count = in.Pod<uint32_t>();
    const uint32_t dim = in.Pod<uint32_t>();
    const uint8_t metric = in.Pod<uint8_t>();
    in.Pod<uint8_t>();
    in.Pod<uint8_t>();
    in.Pod<uint8_t>();

    VdbWriter writer(dim, static_cast<DistanceMetric>(metric));
    std::vector<std::string> texts;
    texts.reserve(chunk_count);
    for (uint32_t i = 0; i < chunk_count; ++i) {
      VdbWriter::ChunkInput c;
      c.book_id = in.Pod<uint8_t>();
      c.subject = in.Pod<uint8_t>();
      c.grade = in.Pod<uint8_t>();
      c.language = in.Pod<uint8_t>();
      c.chapter = in.Pod<uint16_t>();
      c.page = in.Pod<uint16_t>();
      c.token_count = in.Pod<uint16_t>();
      const uint32_t text_len = in.Pod<uint32_t>();
      std::string text = in.Str(text_len);
      writer.AddChunk(c, text);
      texts.push_back(std::move(text));
    }

    std::vector<float> vectors(static_cast<size_t>(chunk_count) * dim);
    if (!vectors.empty()) {
      if (in.p + vectors.size() * sizeof(float) > in.end)
        throw std::runtime_error("vectors truncated");
      std::memcpy(vectors.data(), in.p, vectors.size() * sizeof(float));
    }

    std::fprintf(stderr, "Building BM25 over %u chunks...\n", chunk_count);
    Tokenizer tok;
    BM25Index bm = BM25Index::Build(texts, tok);
    writer.set_bm25_section(bm.Serialize());

    std::fprintf(stderr, "Building HNSW (M=%d, efC=%d, dim=%u)...\n", m,
                 ef_construction, dim);
    writer.set_hnsw_section(HNSWIndex::BuildSerialized(
        vectors, chunk_count, dim, static_cast<DistanceMetric>(metric), m,
        ef_construction));

    writer.Write(output);

    // Verify integrity by reopening.
    auto db = VdbFile::Open(output, /*verify_checksum=*/true);
    std::fprintf(stderr,
                 "Wrote %s: %u chunks, dim=%u, %u BM25 terms, %llu bytes\n",
                 output.c_str(), db->chunk_count(), db->vector_dim(),
                 static_cast<unsigned>(bm.term_count()),
                 static_cast<unsigned long long>(db->file_size()));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vdb_build error: %s\n", e.what());
    return 1;
  }
}
