// Standard English stop-word list (Snowball/NLTK common set). PRD §3.2.3.
// Matched against lowercased, unstemmed tokens before stemming.
#ifndef VECTORDB_TOKENIZER_STOPWORDS_EN_H
#define VECTORDB_TOKENIZER_STOPWORDS_EN_H

#include <string>
#include <string_view>
#include <unordered_set>

namespace vdb {

inline const std::unordered_set<std::string>& EnglishStopwords() {
  static const std::unordered_set<std::string> kStopwords = {
      "a",      "about",  "above",   "after",   "again",   "against",
      "all",    "am",     "an",      "and",     "any",     "are",
      "aren't", "as",     "at",      "be",      "because", "been",
      "before", "being",  "below",   "between", "both",    "but",
      "by",     "can't",  "cannot",  "could",   "couldn't","did",
      "didn't", "do",     "does",    "doesn't", "doing",   "don't",
      "down",   "during", "each",    "few",     "for",     "from",
      "further","had",    "hadn't",  "has",     "hasn't",  "have",
      "haven't","having", "he",      "her",     "here",    "hers",
      "herself","him",    "himself", "his",     "how",     "i",
      "if",     "in",     "into",    "is",      "isn't",   "it",
      "its",    "itself", "just",    "me",      "more",    "most",
      "mustn't","my",     "myself",  "no",      "nor",     "not",
      "of",     "off",    "on",      "once",    "only",    "or",
      "other",  "ought",  "our",     "ours",    "ourselves","out",
      "over",   "own",    "same",    "shan't",  "she",     "should",
      "shouldn't","so",   "some",    "such",    "than",    "that",
      "the",    "their",  "theirs",  "them",    "themselves","then",
      "there",  "these",  "they",    "this",    "those",   "through",
      "to",     "too",    "under",   "until",   "up",      "very",
      "was",    "wasn't", "we",      "were",    "weren't", "what",
      "when",   "where",  "which",   "while",   "who",     "whom",
      "why",    "with",   "won't",   "would",   "wouldn't","you",
      "your",   "yours",  "yourself","yourselves",
  };
  return kStopwords;
}

inline bool IsEnglishStopword(std::string_view token) {
  const auto& set = EnglishStopwords();
  return set.find(std::string(token)) != set.end();
}

}  // namespace vdb

#endif  // VECTORDB_TOKENIZER_STOPWORDS_EN_H
