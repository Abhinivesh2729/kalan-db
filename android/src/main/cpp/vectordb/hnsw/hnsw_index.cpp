#include "hnsw/hnsw_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <random>
#include <unordered_set>

#include "common/errors.h"

namespace vdb {
namespace {

constexpr uint32_t kHnswMagic = 0x5753'4E48u;  // "HNSW" little-endian

// ---- Distance ---------------------------------------------------------------

float Dot(const float* a, const float* b, uint32_t dim) {
  float s = 0.0f;
  for (uint32_t i = 0; i < dim; ++i) s += a[i] * b[i];
  return s;
}

// Lower = closer for all metrics.
float Distance(DistanceMetric metric, const float* a, const float* b,
               uint32_t dim) {
  switch (metric) {
    case kCosine:  // vectors pre-normalized -> cosine distance = 1 - dot
      return 1.0f - Dot(a, b, dim);
    case kDotProduct:
      return -Dot(a, b, dim);
    case kL2:
    default: {
      float s = 0.0f;
      for (uint32_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        s += d * d;
      }
      return s;
    }
  }
}

// ---- In-memory builder ------------------------------------------------------

struct Candidate {
  float dist;
  uint32_t id;
};
struct FartherFirst {  // max-heap by distance
  bool operator()(const Candidate& a, const Candidate& b) const {
    return a.dist < b.dist;
  }
};
struct CloserFirst {  // min-heap by distance
  bool operator()(const Candidate& a, const Candidate& b) const {
    return a.dist > b.dist;
  }
};

class Builder {
 public:
  Builder(const std::vector<float>& vectors, uint32_t node_count, uint32_t dim,
          DistanceMetric metric, int m, int ef_construction, uint32_t seed)
      : dim_(dim),
        metric_(metric),
        m_(m),
        m0_(2 * m),
        ef_construction_(ef_construction),
        node_count_(node_count),
        vectors_(vectors),
        level_mult_(1.0 / std::log(static_cast<double>(m))),
        rng_(seed) {
    if (metric_ == kCosine) NormalizeAll();
    level0_.resize(node_count_);
    upper_.resize(node_count_);
    node_level_.resize(node_count_, 0);
  }

  void Build() {
    for (uint32_t i = 0; i < node_count_; ++i) Insert(i);
  }

  std::vector<uint8_t> Serialize() const;

 private:
  const float* Vec(uint32_t i) const { return vectors_.data() + i * dim_; }
  float Dist(uint32_t a, uint32_t b) const {
    return Distance(metric_, Vec(a), Vec(b), dim_);
  }
  float DistQ(const float* q, uint32_t b) const {
    return Distance(metric_, q, Vec(b), dim_);
  }

  void NormalizeAll() {
    for (uint32_t i = 0; i < node_count_; ++i) {
      float* v = vectors_.data() + i * dim_;
      float norm = 0.0f;
      for (uint32_t d = 0; d < dim_; ++d) norm += v[d] * v[d];
      norm = std::sqrt(norm);
      if (norm > 0.0f) {
        for (uint32_t d = 0; d < dim_; ++d) v[d] /= norm;
      }
    }
  }

  int RandomLevel() {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double r = uni(rng_);
    if (r < 1e-12) r = 1e-12;
    return static_cast<int>(-std::log(r) * level_mult_);
  }

  std::vector<uint32_t>& Links(uint32_t node, int level) {
    return level == 0 ? level0_[node] : upper_[node][level - 1];
  }
  const std::vector<uint32_t>& Links(uint32_t node, int level) const {
    return level == 0 ? level0_[node] : upper_[node][level - 1];
  }

  // Greedy descent at upper levels: returns the closest node found.
  uint32_t GreedyEntry(uint32_t q, uint32_t ep, int from_level,
                       int to_level) const {
    float cur = Dist(q, ep);
    for (int lc = from_level; lc > to_level; --lc) {
      bool changed = true;
      while (changed) {
        changed = false;
        for (uint32_t e : Links(ep, lc)) {
          const float d = Dist(q, e);
          if (d < cur) {
            cur = d;
            ep = e;
            changed = true;
          }
        }
      }
    }
    return ep;
  }

  // Beam search on one level; returns up to `ef` nearest as a vector.
  std::vector<Candidate> SearchLayer(uint32_t q, uint32_t entry, int ef,
                                     int level) const {
    std::unordered_set<uint32_t> visited;
    std::priority_queue<Candidate, std::vector<Candidate>, CloserFirst> cand;
    std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> top;

    const float d0 = Dist(q, entry);
    cand.push({d0, entry});
    top.push({d0, entry});
    visited.insert(entry);

    while (!cand.empty()) {
      const Candidate c = cand.top();
      if (c.dist > top.top().dist && static_cast<int>(top.size()) >= ef) break;
      cand.pop();
      for (uint32_t e : Links(c.id, level)) {
        if (!visited.insert(e).second) continue;
        const float d = Dist(q, e);
        if (d < top.top().dist || static_cast<int>(top.size()) < ef) {
          cand.push({d, e});
          top.push({d, e});
          if (static_cast<int>(top.size()) > ef) top.pop();
        }
      }
    }

    std::vector<Candidate> out;
    out.reserve(top.size());
    while (!top.empty()) {
      out.push_back(top.top());
      top.pop();
    }
    std::reverse(out.begin(), out.end());  // ascending distance
    return out;
  }

  // Select up to `m` closest from candidates (simple heuristic).
  std::vector<uint32_t> SelectNeighbors(std::vector<Candidate> cands,
                                        int m) const {
    std::sort(cands.begin(), cands.end(),
              [](const Candidate& a, const Candidate& b) {
                return a.dist < b.dist;
              });
    std::vector<uint32_t> out;
    const int take = std::min(static_cast<int>(cands.size()), m);
    out.reserve(take);
    for (int i = 0; i < take; ++i) out.push_back(cands[i].id);
    return out;
  }

  void Connect(uint32_t a, uint32_t b, int level) {
    Links(a, level).push_back(b);
  }

  void Prune(uint32_t node, int level) {
    const int max_links = (level == 0) ? m0_ : m_;
    std::vector<uint32_t>& links = Links(node, level);
    if (static_cast<int>(links.size()) <= max_links) return;
    std::vector<Candidate> cands;
    cands.reserve(links.size());
    for (uint32_t e : links) cands.push_back({Dist(node, e), e});
    links = SelectNeighbors(std::move(cands), max_links);
  }

  void Insert(uint32_t q) {
    const int level = RandomLevel();
    node_level_[q] = static_cast<uint32_t>(level);
    upper_[q].resize(level);  // levels 1..level

    if (q == 0) {
      entry_point_ = 0;
      max_level_ = level;
      return;
    }

    uint32_t ep = entry_point_;
    if (max_level_ > level) {
      ep = GreedyEntry(q, ep, max_level_, level);
    }

    const int start = std::min(level, max_level_);
    for (int lc = start; lc >= 0; --lc) {
      std::vector<Candidate> w = SearchLayer(q, ep, ef_construction_, lc);
      const int m = (lc == 0) ? m0_ : m_;
      std::vector<uint32_t> neighbors = SelectNeighbors(w, m);
      for (uint32_t e : neighbors) {
        Connect(q, e, lc);
        Connect(e, q, lc);
        Prune(e, lc);
      }
      if (!w.empty()) ep = w.front().id;
    }

    if (level > max_level_) {
      max_level_ = level;
      entry_point_ = q;
    }
  }

  uint32_t dim_;
  DistanceMetric metric_;
  int m_;
  int m0_;
  int ef_construction_;
  uint32_t node_count_;
  std::vector<float> vectors_;
  double level_mult_;
  std::mt19937 rng_;

  std::vector<std::vector<uint32_t>> level0_;
  std::vector<std::vector<std::vector<uint32_t>>> upper_;
  std::vector<uint32_t> node_level_;
  uint32_t entry_point_ = 0;
  int max_level_ = 0;
};

uint64_t AlignUp4(uint64_t v) { return (v + 3u) & ~uint64_t(3); }

std::vector<uint8_t> Builder::Serialize() const {
  const uint32_t n = node_count_;
  const uint32_t stride0 = static_cast<uint32_t>(m0_) + 1;

  // upper_offset prefix sums (in uint32 words).
  std::vector<uint32_t> upper_off(n + 1, 0);
  const uint32_t strideU = static_cast<uint32_t>(m_) + 1;
  for (uint32_t i = 0; i < n; ++i) {
    upper_off[i + 1] = upper_off[i] + node_level_[i] * strideU;
  }
  const uint64_t upper_words = upper_off[n];

  // Section layout (offsets relative to section start, 4-byte aligned).
  uint64_t off = sizeof(HnswHeader);
  const uint64_t vectors_off = AlignUp4(off);
  off = vectors_off + static_cast<uint64_t>(n) * dim_ * sizeof(float);
  const uint64_t node_level_off = AlignUp4(off);
  off = node_level_off + static_cast<uint64_t>(n) * sizeof(uint32_t);
  const uint64_t upper_off_off = AlignUp4(off);
  off = upper_off_off + static_cast<uint64_t>(n + 1) * sizeof(uint32_t);
  const uint64_t upper_links_off = AlignUp4(off);
  off = upper_links_off + upper_words * sizeof(uint32_t);
  const uint64_t level0_off = AlignUp4(off);
  off = level0_off + static_cast<uint64_t>(n) * stride0 * sizeof(uint32_t);
  const uint64_t total = off;

  std::vector<uint8_t> buf(total, 0);

  HnswHeader h;
  std::memset(&h, 0, sizeof(h));
  h.magic = kHnswMagic;
  h.dim = dim_;
  h.node_count = n;
  h.metric = static_cast<uint8_t>(metric_);
  h.m = static_cast<uint8_t>(m_);
  h.m0 = static_cast<uint8_t>(m0_);
  h.ef_construction = static_cast<uint32_t>(ef_construction_);
  h.entry_point = entry_point_;
  h.max_level = static_cast<uint32_t>(max_level_);
  h.vectors_off = vectors_off;
  h.node_level_off = node_level_off;
  h.upper_off_off = upper_off_off;
  h.upper_links_off = upper_links_off;
  h.level0_off = level0_off;
  h.upper_links_len = upper_words;
  std::memcpy(buf.data(), &h, sizeof(h));

  // vectors
  if (n > 0) {
    std::memcpy(buf.data() + vectors_off, vectors_.data(),
                static_cast<size_t>(n) * dim_ * sizeof(float));
  }
  // node levels
  auto* nl = reinterpret_cast<uint32_t*>(buf.data() + node_level_off);
  for (uint32_t i = 0; i < n; ++i) nl[i] = node_level_[i];
  // upper offsets
  auto* uo = reinterpret_cast<uint32_t*>(buf.data() + upper_off_off);
  for (uint32_t i = 0; i <= n; ++i) uo[i] = upper_off[i];
  // upper links
  auto* ul = reinterpret_cast<uint32_t*>(buf.data() + upper_links_off);
  for (uint32_t i = 0; i < n; ++i) {
    for (uint32_t lvl = 1; lvl <= node_level_[i]; ++lvl) {
      const std::vector<uint32_t>& links = upper_[i][lvl - 1];
      uint32_t* block = ul + upper_off[i] + (lvl - 1) * strideU;
      block[0] = static_cast<uint32_t>(links.size());
      for (size_t j = 0; j < links.size(); ++j) block[1 + j] = links[j];
    }
  }
  // level 0 links
  auto* l0 = reinterpret_cast<uint32_t*>(buf.data() + level0_off);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t* block = l0 + static_cast<uint64_t>(i) * stride0;
    const std::vector<uint32_t>& links = level0_[i];
    block[0] = static_cast<uint32_t>(links.size());
    for (size_t j = 0; j < links.size(); ++j) block[1 + j] = links[j];
  }
  return buf;
}

}  // namespace

std::vector<uint8_t> HNSWIndex::BuildSerialized(const std::vector<float>& vectors,
                                                uint32_t node_count,
                                                uint32_t dim,
                                                DistanceMetric metric, int m,
                                                int ef_construction,
                                                uint32_t seed) {
  if (dim == 0 || static_cast<uint64_t>(node_count) * dim != vectors.size()) {
    throw VdbException(ErrorCode::kInvalidArgument,
                       "vector buffer size does not match node_count * dim");
  }
  Builder b(vectors, node_count, dim, metric, m, ef_construction, seed);
  b.Build();
  return b.Serialize();
}

HNSWIndex HNSWIndex::Build(const std::vector<float>& vectors,
                           uint32_t node_count, uint32_t dim,
                           DistanceMetric metric, int m, int ef_construction) {
  HNSWIndex idx;
  idx.owned_ = BuildSerialized(vectors, node_count, dim, metric, m,
                               ef_construction);
  idx.Bind(idx.owned_.data(), idx.owned_.size());
  return idx;
}

HNSWIndex HNSWIndex::Load(const ByteRegion& region) {
  HNSWIndex idx;
  idx.Bind(region.data, region.size);
  return idx;
}

void HNSWIndex::Bind(const uint8_t* base, size_t size) {
  if (size < sizeof(HnswHeader)) {
    throw VdbException(ErrorCode::kCorrupt, "HNSW section too small");
  }
  base_ = base;
  size_ = size;
  header_ = reinterpret_cast<const HnswHeader*>(base_);
  if (header_->magic != kHnswMagic) {
    throw VdbException(ErrorCode::kCorrupt, "bad HNSW magic");
  }
}

std::vector<SearchHit> HNSWIndex::Search(const float* query, int top_k,
                                         int ef_search,
                                         const Bitset* allowed) const {
  const HnswHeader& h = *header_;
  std::vector<SearchHit> out;
  if (top_k <= 0 || h.node_count == 0) return out;

  const DistanceMetric metric = static_cast<DistanceMetric>(h.metric);
  const uint32_t dim = h.dim;
  const uint32_t stride0 = h.m0 + 1u;
  const uint32_t strideU = h.m + 1u;

  const auto* vectors = reinterpret_cast<const float*>(base_ + h.vectors_off);
  const auto* upper_off =
      reinterpret_cast<const uint32_t*>(base_ + h.upper_off_off);
  const auto* upper_links =
      reinterpret_cast<const uint32_t*>(base_ + h.upper_links_off);
  const auto* level0 = reinterpret_cast<const uint32_t*>(base_ + h.level0_off);

  auto vec = [&](uint32_t i) { return vectors + static_cast<uint64_t>(i) * dim; };

  // Normalize query for cosine (vectors are stored normalized).
  std::vector<float> qbuf;
  const float* q = query;
  if (metric == kCosine) {
    qbuf.assign(query, query + dim);
    float norm = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) norm += qbuf[d] * qbuf[d];
    norm = std::sqrt(norm);
    if (norm > 0.0f)
      for (uint32_t d = 0; d < dim; ++d) qbuf[d] /= norm;
    q = qbuf.data();
  }
  auto distq = [&](uint32_t i) { return Distance(metric, q, vec(i), dim); };

  // Returns (count, ptr) of neighbours for node at level.
  auto neighbors = [&](uint32_t node, uint32_t level, uint32_t* count) {
    if (level == 0) {
      const uint32_t* block = level0 + static_cast<uint64_t>(node) * stride0;
      *count = std::min(block[0], static_cast<uint32_t>(h.m0));
      return block + 1;
    }
    const uint32_t* block =
        upper_links + upper_off[node] + (level - 1) * strideU;
    *count = std::min(block[0], static_cast<uint32_t>(h.m));
    return block + 1;
  };

  // Greedy descent from the entry point to level 1.
  uint32_t ep = h.entry_point;
  float cur = distq(ep);
  for (uint32_t lc = h.max_level; lc >= 1; --lc) {
    bool changed = true;
    while (changed) {
      changed = false;
      uint32_t cnt = 0;
      const uint32_t* nb = neighbors(ep, lc, &cnt);
      for (uint32_t i = 0; i < cnt; ++i) {
        const float d = distq(nb[i]);
        if (d < cur) {
          cur = d;
          ep = nb[i];
          changed = true;
        }
      }
    }
  }

  // Level-0 beam search. Traverse the full graph but only collect eligible
  // nodes into the result set (connectivity-preserving pre-filter, PRD §3.3.2).
  const int ef = std::max(ef_search, top_k);
  std::unordered_set<uint32_t> visited;
  std::priority_queue<Candidate, std::vector<Candidate>, CloserFirst> cand;
  std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> top;

  auto eligible = [&](uint32_t id) {
    return allowed == nullptr || (id < allowed->size() && allowed->test(id));
  };

  const float d0 = distq(ep);
  cand.push({d0, ep});
  visited.insert(ep);
  if (eligible(ep)) top.push({d0, ep});

  while (!cand.empty()) {
    const Candidate c = cand.top();
    const bool top_full = static_cast<int>(top.size()) >= ef;
    if (top_full && c.dist > top.top().dist) break;
    cand.pop();
    uint32_t cnt = 0;
    const uint32_t* nb = neighbors(c.id, 0, &cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
      const uint32_t e = nb[i];
      if (!visited.insert(e).second) continue;
      const float d = distq(e);
      const bool want = static_cast<int>(top.size()) < ef ||
                        d < top.top().dist;
      if (want) {
        cand.push({d, e});
        if (eligible(e)) {
          top.push({d, e});
          if (static_cast<int>(top.size()) > ef) top.pop();
        }
      }
    }
  }

  std::vector<Candidate> res;
  res.reserve(top.size());
  while (!top.empty()) {
    res.push_back(top.top());
    top.pop();
  }
  std::sort(res.begin(), res.end(),
            [](const Candidate& a, const Candidate& b) {
              return a.dist < b.dist;
            });
  const size_t k = std::min(static_cast<size_t>(top_k), res.size());
  out.reserve(k);
  for (size_t i = 0; i < k; ++i) out.push_back({res[i].id, res[i].dist});
  return out;
}

}  // namespace vdb
