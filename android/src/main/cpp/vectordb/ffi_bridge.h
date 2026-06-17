// C-compatible FFI surface for the VectorDB engine (PRD §7).
//
// Only plain-C types cross this boundary. Every entry point catches all C++
// exceptions and reports failure via return codes / vdb_last_error (PRD §11);
// the native library never propagates an exception or calls std::abort().
#ifndef VECTORDB_FFI_BRIDGE_H
#define VECTORDB_FFI_BRIDGE_H

#include <stdint.h>

#if defined(_WIN32)
#define VDB_EXPORT __declspec(dllexport)
#else
#define VDB_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---- Version probes ---------------------------------------------------------
VDB_EXPORT uint32_t vdb_format_version(void);
VDB_EXPORT int32_t vdb_abi_version(void);

// ---- Opaque handles ---------------------------------------------------------
typedef struct VDB VDB;
typedef struct VDBResults VDBResults;

// ---- Config -----------------------------------------------------------------
typedef struct {
  int ef_search;        // default 50
  int verify_checksum;  // 1 = verify on open, 0 = skip
} VDBConfig;

// ---- Metadata filter --------------------------------------------------------
typedef struct {
  int subject;             // -1 = no filter; else SubjectEnum value
  int grade;               // -1 = no filter; else 1-12
  int chapter;             // -1 = no filter
  int language;            // -1 = no filter; else LanguageEnum value
  const uint8_t* book_ids; // NULL = no filter; else allowed book ids
  int book_ids_count;
} VDBFilter;

// ---- Single result ----------------------------------------------------------
typedef struct {
  uint32_t chunk_id;
  float score;         // RRF fused (hybrid) or raw score (single mode)
  float vector_score;  // cosine similarity in [0,1]
  float bm25_score;    // raw BM25 score
  const char* text;    // UTF-8, valid until vdb_results_free()
  uint8_t subject;
  uint8_t grade;
  uint16_t chapter;
  uint16_t page;
  uint8_t language;
  uint8_t book_id;
} VDBResult;

// ---- Stats ------------------------------------------------------------------
typedef struct {
  uint32_t chunk_count;
  uint32_t vector_dim;
  uint8_t distance_fn;
  uint64_t file_size_bytes;
} VDBStats;

// ---- Single chunk -----------------------------------------------------------
typedef struct {
  const char* text;  // heap-allocated UTF-8; free with vdb_chunk_free()
  uint32_t chunk_id;
  uint8_t subject;
  uint8_t grade;
  uint8_t language;
  uint8_t book_id;
  uint16_t chapter;
  uint16_t page;
  uint16_t token_count;
} VDBChunk;

// ---- Lifecycle --------------------------------------------------------------
// Returns a handle (non-NULL on allocation success). If opening failed,
// vdb_is_open() returns 0 and vdb_last_error() describes the problem.
VDB_EXPORT VDB* vdb_open(const char* path, const VDBConfig* config);
VDB_EXPORT int vdb_is_open(VDB* db);
VDB_EXPORT void vdb_close(VDB* db);
// Last error message for the handle; never NULL.
VDB_EXPORT const char* vdb_last_error(VDB* db);

// ---- Search -----------------------------------------------------------------
// query_vector: float32[vec_dim] (NULL for keyword-only).
// query_text:   UTF-8 (NULL for vector-only).
// search_mode:  0=vector, 1=keyword, 2=hybrid.
// Returns NULL on error (see vdb_last_error).
VDB_EXPORT VDBResults* vdb_search(VDB* db, const float* query_vector,
                                  int vec_dim, const char* query_text,
                                  int top_k, int search_mode, float alpha,
                                  const VDBFilter* filter);

VDB_EXPORT int vdb_results_count(const VDBResults* rs);
VDB_EXPORT const VDBResult* vdb_results_get(const VDBResults* rs, int idx);
VDB_EXPORT void vdb_results_free(VDBResults* rs);

// ---- Single chunk fetch -----------------------------------------------------
// Returns 1 on success (fills *out), 0 if not found. Caller frees with
// vdb_chunk_free().
VDB_EXPORT int vdb_get_chunk(VDB* db, uint32_t chunk_id, VDBChunk* out);
VDB_EXPORT void vdb_chunk_free(VDBChunk* chunk);

// ---- Stats ------------------------------------------------------------------
VDB_EXPORT void vdb_stats(VDB* db, VDBStats* out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // VECTORDB_FFI_BRIDGE_H
