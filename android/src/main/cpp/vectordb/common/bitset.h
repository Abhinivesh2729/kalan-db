// Compact dynamic bitset used as the metadata pre-filter allow-list
// (PRD §3.3.2). Indexed by internal chunk id (0..N-1).
#ifndef VECTORDB_COMMON_BITSET_H
#define VECTORDB_COMMON_BITSET_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vdb {

class Bitset {
 public:
  Bitset() = default;

  explicit Bitset(size_t n, bool value = false) { reset(n, value); }

  void reset(size_t n, bool value = false) {
    nbits_ = n;
    words_.assign((n + 63) / 64, value ? ~0ULL : 0ULL);
    if (value) ClearTrailing();
  }

  size_t size() const noexcept { return nbits_; }

  // Caller guarantees i < size().
  void set(size_t i) { words_[i >> 6] |= (1ULL << (i & 63)); }
  void clear(size_t i) { words_[i >> 6] &= ~(1ULL << (i & 63)); }
  bool test(size_t i) const { return (words_[i >> 6] >> (i & 63)) & 1ULL; }

  size_t count() const {
    size_t c = 0;
    for (uint64_t w : words_) c += static_cast<size_t>(__builtin_popcountll(w));
    return c;
  }

 private:
  void ClearTrailing() {
    const size_t rem = nbits_ & 63;
    if (rem != 0 && !words_.empty()) words_.back() &= (1ULL << rem) - 1ULL;
  }

  size_t nbits_ = 0;
  std::vector<uint64_t> words_;
};

}  // namespace vdb

#endif  // VECTORDB_COMMON_BITSET_H
