#include "metadata/metadata_filter.h"

#include <algorithm>

namespace vdb {

Bitset BuildAllowList(const VdbFile& db, const MetadataFilter& f) {
  const uint32_t n = db.chunk_count();
  Bitset allow(n, false);
  const ChunkMeta* meta = db.metadata();

  for (uint32_t i = 0; i < n; ++i) {
    const ChunkMeta& m = meta[i];
    if (f.subject >= 0 && m.subject != f.subject) continue;
    if (f.grade >= 0 && m.grade != f.grade) continue;
    if (f.chapter >= 0 && m.chapter != f.chapter) continue;
    if (f.language >= 0 && m.language != f.language) continue;
    if (!f.book_ids.empty()) {
      if (std::find(f.book_ids.begin(), f.book_ids.end(), m.book_id) ==
          f.book_ids.end()) {
        continue;
      }
    }
    allow.set(i);
  }
  return allow;
}

}  // namespace vdb
