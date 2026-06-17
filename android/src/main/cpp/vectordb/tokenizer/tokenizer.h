// Unicode-aware tokenizer (PRD §3.2.3). English pipeline is implemented;
// the script-detection seam (Latin vs Tamil U+0B80–U+0BFF) is in place so the
// Tamil pipeline can be added (M8) without restructuring callers.
//
// English: lowercase -> split on whitespace/ASCII punctuation -> stop-word
// removal -> Porter stemming. Pure-digit and mixed alphanumeric tokens are
// kept lowercased without stemming.
#ifndef VECTORDB_TOKENIZER_TOKENIZER_H
#define VECTORDB_TOKENIZER_TOKENIZER_H

#include <string>
#include <string_view>
#include <vector>

namespace vdb {

class Tokenizer {
 public:
  Tokenizer() = default;

  // Produces the normalized index/query terms for `text`.
  std::vector<std::string> Tokenize(std::string_view text) const;
};

}  // namespace vdb

#endif  // VECTORDB_TOKENIZER_TOKENIZER_H
