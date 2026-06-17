// vdb_query — host spot-check tool: opens a .vdb and runs a search, printing
// the top results. Used to sanity-check builder output (PRD §6 verification).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "core.h"

using namespace vdb;

static std::vector<float> ReadFloats(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  std::vector<float> v;
  if (!f) return v;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  v.resize(static_cast<size_t>(sz) / sizeof(float));
  if (!v.empty()) {
    size_t got = std::fread(v.data(), sizeof(float), v.size(), f);
    (void)got;
  }
  std::fclose(f);
  return v;
}

int main(int argc, char** argv) {
  std::string db_path, text, qvec_path;
  int mode = 2, top_k = 5, bench = 0;
  float alpha = 0.7f;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--db") db_path = next();
    else if (a == "--text") text = next();
    else if (a == "--qvec") qvec_path = next();
    else if (a == "--mode") mode = std::stoi(next());
    else if (a == "--top-k") top_k = std::stoi(next());
    else if (a == "--alpha") alpha = std::stof(next());
    else if (a == "--bench") bench = std::stoi(next());
  }
  if (db_path.empty()) {
    std::fprintf(stderr, "usage: vdb_query --db f.vdb [--text q] [--qvec f] "
                         "[--mode 0|1|2] [--top-k 5]\n");
    return 2;
  }
  try {
    auto e = Engine::Open(db_path, {});
    std::vector<float> qv = qvec_path.empty() ? std::vector<float>()
                                              : ReadFloats(qvec_path);
    const std::string* tp = text.empty() ? nullptr : &text;
    const float* qp = qv.empty() ? nullptr : qv.data();
    const int qd = static_cast<int>(qv.size());

    if (bench > 0) {
      // Warm up the page cache, then time `bench` iterations.
      for (int i = 0; i < 5; ++i)
        e->Search(qp, qd, tp, top_k, static_cast<SearchMode>(mode), alpha,
                  nullptr);
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < bench; ++i)
        e->Search(qp, qd, tp, top_k, static_cast<SearchMode>(mode), alpha,
                  nullptr);
      const auto t1 = std::chrono::steady_clock::now();
      const double us =
          std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
              .count();
      std::printf("mode=%d iters=%d avg=%.3f ms\n", mode, bench,
                  us / 1000.0 / bench);
      return 0;
    }

    auto rows = e->Search(qp, qd, tp, top_k, static_cast<SearchMode>(mode),
                          alpha, nullptr);
    std::printf("query text: \"%s\"  mode=%d  results=%zu\n", text.c_str(),
                mode, rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      const ResultRow& r = rows[i];
      const ChunkMeta& m = e->file().chunk_meta(r.chunk_id);
      std::string snippet(e->file().chunk_text(r.chunk_id));
      if (snippet.size() > 140) snippet = snippet.substr(0, 140) + "...";
      std::printf("  #%zu chunk=%u page=%u score=%.4f vec=%.3f bm25=%.3f\n      %s\n",
                  i + 1, r.chunk_id, m.page, r.score, r.vector_score,
                  r.bm25_score, snippet.c_str());
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
}
