#include "bm25/bm25_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/errors.h"

namespace vdb {
namespace {

constexpr uint32_t kBm25Magic = 0x35324D42u;  // "BM25" little-endian

template <typename T>
void AppendPod(std::vector<uint8_t>& out, T v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  out.insert(out.end(), p, p + sizeof(T));
}

// Bounds-checked little-endian reader over a byte region.
class Reader {
 public:
  Reader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  template <typename T>
  T Pod() {
    if (pos_ + sizeof(T) > size_)
      throw VdbException(ErrorCode::kCorrupt, "BM25 section truncated");
    T v;
    std::memcpy(&v, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }

  std::string Bytes(size_t n) {
    if (pos_ + n > size_)
      throw VdbException(ErrorCode::kCorrupt, "BM25 string truncated");
    std::string s(reinterpret_cast<const char*>(data_ + pos_), n);
    pos_ += n;
    return s;
  }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

}  // namespace

BM25Index BM25Index::Build(const std::vector<std::string>& texts,
                           const Tokenizer& tok, float k1, float b) {
  BM25Index idx;
  idx.k1_ = k1;
  idx.b_ = b;
  idx.n_docs_ = static_cast<uint32_t>(texts.size());
  idx.doc_len_.resize(texts.size(), 0);

  uint64_t total_len = 0;
  for (size_t doc = 0; doc < texts.size(); ++doc) {
    const std::vector<std::string> terms = tok.Tokenize(texts[doc]);
    idx.doc_len_[doc] = static_cast<uint32_t>(terms.size());
    total_len += terms.size();

    // Term frequencies within this document.
    std::unordered_map<std::string, uint32_t> tf;
    for (const std::string& t : terms) ++tf[t];
    for (const auto& kv : tf) {
      idx.postings_[kv.first].push_back(
          {static_cast<uint32_t>(doc), kv.second});
    }
  }
  idx.avgdl_ = texts.empty()
                   ? 0.0f
                   : static_cast<float>(total_len) / static_cast<float>(texts.size());
  return idx;
}

std::vector<uint8_t> BM25Index::Serialize() const {
  std::vector<uint8_t> out;
  AppendPod(out, kBm25Magic);
  AppendPod(out, n_docs_);
  AppendPod(out, k1_);
  AppendPod(out, b_);
  AppendPod(out, avgdl_);
  for (uint32_t len : doc_len_) AppendPod(out, len);

  // Deterministic term order (lexicographic) so output is reproducible.
  std::vector<const std::string*> terms;
  terms.reserve(postings_.size());
  for (const auto& kv : postings_) terms.push_back(&kv.first);
  std::sort(terms.begin(), terms.end(),
            [](const std::string* a, const std::string* b) { return *a < *b; });

  AppendPod(out, static_cast<uint32_t>(terms.size()));
  for (const std::string* term : terms) {
    const std::vector<Posting>& plist = postings_.at(*term);
    AppendPod(out, static_cast<uint32_t>(term->size()));
    out.insert(out.end(), term->begin(), term->end());
    AppendPod(out, static_cast<uint32_t>(plist.size()));
    for (const Posting& p : plist) {
      AppendPod(out, p.doc_id);
      AppendPod(out, p.tf);
    }
  }
  return out;
}

BM25Index BM25Index::Load(const ByteRegion& region) {
  Reader r(region.data, region.size);
  if (r.Pod<uint32_t>() != kBm25Magic)
    throw VdbException(ErrorCode::kCorrupt, "bad BM25 magic");

  BM25Index idx;
  idx.n_docs_ = r.Pod<uint32_t>();
  idx.k1_ = r.Pod<float>();
  idx.b_ = r.Pod<float>();
  idx.avgdl_ = r.Pod<float>();
  idx.doc_len_.resize(idx.n_docs_);
  for (uint32_t i = 0; i < idx.n_docs_; ++i) idx.doc_len_[i] = r.Pod<uint32_t>();

  const uint32_t term_count = r.Pod<uint32_t>();
  idx.postings_.reserve(term_count);
  for (uint32_t i = 0; i < term_count; ++i) {
    const uint32_t tlen = r.Pod<uint32_t>();
    std::string term = r.Bytes(tlen);
    const uint32_t df = r.Pod<uint32_t>();
    std::vector<Posting> plist(df);
    for (uint32_t j = 0; j < df; ++j) {
      plist[j].doc_id = r.Pod<uint32_t>();
      plist[j].tf = r.Pod<uint32_t>();
    }
    idx.postings_.emplace(std::move(term), std::move(plist));
  }
  return idx;
}

std::vector<SearchHit> BM25Index::Search(const std::string& query,
                                         const Tokenizer& tok, int top_k,
                                         const Bitset* allowed) const {
  std::vector<SearchHit> empty;
  if (top_k <= 0 || n_docs_ == 0) return empty;

  // Unique query terms.
  std::vector<std::string> qterms = tok.Tokenize(query);
  std::sort(qterms.begin(), qterms.end());
  qterms.erase(std::unique(qterms.begin(), qterms.end()), qterms.end());

  std::unordered_map<uint32_t, float> scores;
  const float N = static_cast<float>(n_docs_);
  for (const std::string& term : qterms) {
    auto it = postings_.find(term);
    if (it == postings_.end()) continue;
    const std::vector<Posting>& plist = it->second;
    const float df = static_cast<float>(plist.size());
    // BM25 IDF (always non-negative form).
    const float idf = std::log(1.0f + (N - df + 0.5f) / (df + 0.5f));
    for (const Posting& p : plist) {
      if (allowed != nullptr && !allowed->test(p.doc_id)) continue;
      const float dl = static_cast<float>(doc_len_[p.doc_id]);
      const float tf = static_cast<float>(p.tf);
      const float denom = tf + k1_ * (1.0f - b_ + b_ * dl / avgdl_);
      scores[p.doc_id] += idf * (tf * (k1_ + 1.0f)) / denom;
    }
  }

  std::vector<SearchHit> hits;
  hits.reserve(scores.size());
  for (const auto& kv : scores) hits.push_back({kv.first, kv.second});

  const size_t k = std::min(static_cast<size_t>(top_k), hits.size());
  std::partial_sort(
      hits.begin(), hits.begin() + k, hits.end(),
      [](const SearchHit& a, const SearchHit& b) { return a.score > b.score; });
  hits.resize(k);
  return hits;
}

}  // namespace vdb
