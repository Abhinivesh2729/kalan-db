#include "ffi_bridge.h"

#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "core.h"
#include "version.h"

using namespace vdb;

// ---- Handle definitions -----------------------------------------------------

struct VDB {
  std::unique_ptr<Engine> engine;
  std::string last_error;
};

struct VDBResults {
  std::vector<VDBResult> items;
  std::vector<std::string> texts;  // owns the text backing VDBResult::text
};

namespace {

void SetError(VDB* db, const char* msg) {
  if (db != nullptr) db->last_error = msg;
}

MetadataFilter ToFilter(const VDBFilter* f) {
  MetadataFilter mf;
  if (f == nullptr) return mf;
  mf.subject = f->subject;
  mf.grade = f->grade;
  mf.chapter = f->chapter;
  mf.language = f->language;
  if (f->book_ids != nullptr && f->book_ids_count > 0) {
    mf.book_ids.assign(f->book_ids, f->book_ids + f->book_ids_count);
  }
  return mf;
}

}  // namespace

extern "C" {

uint32_t vdb_format_version(void) { return VDB_FORMAT_VERSION; }
int32_t vdb_abi_version(void) { return VDB_ABI_VERSION; }

VDB* vdb_open(const char* path, const VDBConfig* config) {
  VDB* db = new (std::nothrow) VDB();
  if (db == nullptr) return nullptr;
  try {
    EngineConfig cfg;
    if (config != nullptr) {
      cfg.ef_search = config->ef_search > 0 ? config->ef_search : 50;
      cfg.verify_checksum = config->verify_checksum != 0;
    }
    db->engine = Engine::Open(path != nullptr ? path : "", cfg);
    db->last_error.clear();
  } catch (const std::exception& e) {
    SetError(db, e.what());
  } catch (...) {
    SetError(db, "unknown error opening database");
  }
  return db;
}

int vdb_is_open(VDB* db) {
  return (db != nullptr && db->engine != nullptr) ? 1 : 0;
}

void vdb_close(VDB* db) { delete db; }

const char* vdb_last_error(VDB* db) {
  if (db == nullptr) return "null database handle";
  return db->last_error.c_str();
}

VDBResults* vdb_search(VDB* db, const float* query_vector, int vec_dim,
                       const char* query_text, int top_k, int search_mode,
                       float alpha, const VDBFilter* filter) {
  if (db == nullptr || db->engine == nullptr) return nullptr;
  try {
    const MetadataFilter mf = ToFilter(filter);
    const MetadataFilter* mfp = (filter != nullptr) ? &mf : nullptr;
    std::string text;
    const std::string* textp = nullptr;
    if (query_text != nullptr) {
      text = query_text;
      textp = &text;
    }

    const std::vector<ResultRow> rows = db->engine->Search(
        query_vector, vec_dim, textp, top_k,
        static_cast<SearchMode>(search_mode), alpha, mfp);

    auto* out = new (std::nothrow) VDBResults();
    if (out == nullptr) {
      SetError(db, "out of memory");
      return nullptr;
    }
    const VdbFile& f = db->engine->file();
    out->items.reserve(rows.size());
    out->texts.reserve(rows.size());
    // Fill texts first (reserved -> stable c_str pointers), then items.
    for (const ResultRow& r : rows) {
      out->texts.emplace_back(db->engine->file().chunk_text(r.chunk_id));
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      const ResultRow& r = rows[i];
      const ChunkMeta& m = f.chunk_meta(r.chunk_id);
      VDBResult vr;
      vr.chunk_id = r.chunk_id;
      vr.score = r.score;
      vr.vector_score = r.vector_score;
      vr.bm25_score = r.bm25_score;
      vr.text = out->texts[i].c_str();
      vr.subject = m.subject;
      vr.grade = m.grade;
      vr.chapter = m.chapter;
      vr.page = m.page;
      vr.language = m.language;
      vr.book_id = m.book_id;
      out->items.push_back(vr);
    }
    db->last_error.clear();
    return out;
  } catch (const std::exception& e) {
    SetError(db, e.what());
    return nullptr;
  } catch (...) {
    SetError(db, "unknown search error");
    return nullptr;
  }
}

int vdb_results_count(const VDBResults* rs) {
  return rs == nullptr ? 0 : static_cast<int>(rs->items.size());
}

const VDBResult* vdb_results_get(const VDBResults* rs, int idx) {
  if (rs == nullptr || idx < 0 ||
      idx >= static_cast<int>(rs->items.size())) {
    return nullptr;
  }
  return &rs->items[static_cast<size_t>(idx)];
}

void vdb_results_free(VDBResults* rs) { delete rs; }

int vdb_get_chunk(VDB* db, uint32_t chunk_id, VDBChunk* out) {
  if (db == nullptr || db->engine == nullptr || out == nullptr) return 0;
  try {
    const VdbFile& f = db->engine->file();
    if (chunk_id >= f.chunk_count()) return 0;
    const ChunkMeta& m = f.chunk_meta(chunk_id);
    const std::string_view text = f.chunk_text(chunk_id);

    char* buf = static_cast<char*>(std::malloc(text.size() + 1));
    if (buf == nullptr) {
      SetError(db, "out of memory");
      return 0;
    }
    std::memcpy(buf, text.data(), text.size());
    buf[text.size()] = '\0';

    out->text = buf;
    out->chunk_id = m.chunk_id;
    out->subject = m.subject;
    out->grade = m.grade;
    out->language = m.language;
    out->book_id = m.book_id;
    out->chapter = m.chapter;
    out->page = m.page;
    out->token_count = m.token_count;
    db->last_error.clear();
    return 1;
  } catch (const std::exception& e) {
    SetError(db, e.what());
    return 0;
  } catch (...) {
    SetError(db, "unknown get_chunk error");
    return 0;
  }
}

void vdb_chunk_free(VDBChunk* chunk) {
  if (chunk == nullptr) return;
  std::free(const_cast<char*>(chunk->text));
  chunk->text = nullptr;
}

void vdb_stats(VDB* db, VDBStats* out) {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  if (db == nullptr || db->engine == nullptr) return;
  const VdbFile& f = db->engine->file();
  out->chunk_count = f.chunk_count();
  out->vector_dim = f.vector_dim();
  out->distance_fn = f.header().distance_fn;
  out->file_size_bytes = f.file_size();
}

}  // extern "C"
