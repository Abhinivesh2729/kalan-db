// Self-contained XXH64 implementation (canonical algorithm by Yann Collet).
//
// PRD §4.5 requires xxHash64 over the file body for integrity validation.
// Vendoring the single, dependency-free function keeps us within the
// "C++ standard library only" spirit (PRD §11) — no external xxHash library.
//
// ARM64 / x86-64 are little-endian; reads use memcpy so they are alignment-safe.
#ifndef VECTORDB_COMMON_XXHASH64_H
#define VECTORDB_COMMON_XXHASH64_H

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vdb {
namespace xxh_detail {

constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
constexpr uint64_t kPrime3 = 0x165667B19E3779F9ULL;
constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

inline uint64_t Rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t Read64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint32_t Read32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline uint64_t Round(uint64_t acc, uint64_t input) {
  acc += input * kPrime2;
  acc = Rotl(acc, 31);
  acc *= kPrime1;
  return acc;
}

inline uint64_t MergeRound(uint64_t acc, uint64_t val) {
  val = Round(0, val);
  acc ^= val;
  acc = acc * kPrime1 + kPrime4;
  return acc;
}

}  // namespace xxh_detail

// Computes the 64-bit xxHash of [data, data+len) with the given seed.
inline uint64_t XXHash64(const void* data, size_t len, uint64_t seed = 0) {
  using namespace xxh_detail;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  const uint8_t* const end = p + len;
  uint64_t h64;

  if (len >= 32) {
    const uint8_t* const limit = end - 32;
    uint64_t v1 = seed + kPrime1 + kPrime2;
    uint64_t v2 = seed + kPrime2;
    uint64_t v3 = seed + 0;
    uint64_t v4 = seed - kPrime1;
    do {
      v1 = Round(v1, Read64(p));
      p += 8;
      v2 = Round(v2, Read64(p));
      p += 8;
      v3 = Round(v3, Read64(p));
      p += 8;
      v4 = Round(v4, Read64(p));
      p += 8;
    } while (p <= limit);

    h64 = Rotl(v1, 1) + Rotl(v2, 7) + Rotl(v3, 12) + Rotl(v4, 18);
    h64 = MergeRound(h64, v1);
    h64 = MergeRound(h64, v2);
    h64 = MergeRound(h64, v3);
    h64 = MergeRound(h64, v4);
  } else {
    h64 = seed + kPrime5;
  }

  h64 += static_cast<uint64_t>(len);

  while (p + 8 <= end) {
    const uint64_t k1 = Round(0, Read64(p));
    h64 ^= k1;
    h64 = Rotl(h64, 27) * kPrime1 + kPrime4;
    p += 8;
  }
  if (p + 4 <= end) {
    h64 ^= static_cast<uint64_t>(Read32(p)) * kPrime1;
    h64 = Rotl(h64, 23) * kPrime2 + kPrime3;
    p += 4;
  }
  while (p < end) {
    h64 ^= static_cast<uint64_t>(*p) * kPrime5;
    h64 = Rotl(h64, 11) * kPrime1;
    ++p;
  }

  h64 ^= h64 >> 33;
  h64 *= kPrime2;
  h64 ^= h64 >> 29;
  h64 *= kPrime3;
  h64 ^= h64 >> 32;
  return h64;
}

}  // namespace vdb

#endif  // VECTORDB_COMMON_XXHASH64_H
