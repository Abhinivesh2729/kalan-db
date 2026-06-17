// Metadata pre-filter (PRD §3.3.2). Builds a Bitset allow-list from the
// metadata array before ANN/BM25 search so both only traverse eligible chunks.
#ifndef VECTORDB_METADATA_METADATA_FILTER_H
#define VECTORDB_METADATA_METADATA_FILTER_H

#include <cstdint>
#include <vector>

#include "common/bitset.h"
#include "storage/vdb_file.h"

namespace vdb {

// AND of all set conditions; book_ids is list membership. -1 / empty = any.
struct MetadataFilter {
  int subject = -1;
  int grade = -1;
  int chapter = -1;
  int language = -1;
  std::vector<uint8_t> book_ids;

  bool IsEmpty() const {
    return subject < 0 && grade < 0 && chapter < 0 && language < 0 &&
           book_ids.empty();
  }
};

// Marks eligible chunk ids. Returns a bitset of size db.chunk_count().
Bitset BuildAllowList(const VdbFile& db, const MetadataFilter& filter);

}  // namespace vdb

#endif  // VECTORDB_METADATA_METADATA_FILTER_H
