// Porter stemming algorithm (Porter, 1980). PRD §3.2.3 English processing.
// Faithful port of M.F. Porter's reference implementation (tartarus.org),
// including the documented "-DEPARTURE-" rules used by the distributed version.
#ifndef VECTORDB_TOKENIZER_PORTER_STEMMER_H
#define VECTORDB_TOKENIZER_PORTER_STEMMER_H

#include <string>

namespace vdb {

// Stems a lowercase ASCII-alphabetic word. Words of length <= 2 are returned
// unchanged. Input is assumed to be already lowercased [a-z].
std::string PorterStem(const std::string& word);

}  // namespace vdb

#endif  // VECTORDB_TOKENIZER_PORTER_STEMMER_H
