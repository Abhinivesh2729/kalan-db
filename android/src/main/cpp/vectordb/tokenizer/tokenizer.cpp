#include "tokenizer/tokenizer.h"

#include <cctype>
#include <cstdint>

#include "tokenizer/porter_stemmer.h"
#include "tokenizer/stopwords_en.h"

namespace vdb {
namespace {

// Minimal UTF-8 decoder. On a malformed byte it emits U+FFFD and advances one
// byte, so corrupt input never loops or reads out of bounds.
uint32_t DecodeUtf8(std::string_view s, size_t& i) {
  const unsigned char c0 = static_cast<unsigned char>(s[i]);
  if (c0 < 0x80) {
    ++i;
    return c0;
  }
  size_t extra;
  uint32_t cp;
  if ((c0 & 0xE0) == 0xC0) {
    extra = 1;
    cp = c0 & 0x1F;
  } else if ((c0 & 0xF0) == 0xE0) {
    extra = 2;
    cp = c0 & 0x0F;
  } else if ((c0 & 0xF8) == 0xF0) {
    extra = 3;
    cp = c0 & 0x07;
  } else {
    ++i;
    return 0xFFFD;
  }
  if (i + extra >= s.size()) {
    // truncated multi-byte sequence at end of input
    ++i;
    return 0xFFFD;
  }
  for (size_t k = 1; k <= extra; ++k) {
    const unsigned char cc = static_cast<unsigned char>(s[i + k]);
    if ((cc & 0xC0) != 0x80) {
      ++i;
      return 0xFFFD;
    }
    cp = (cp << 6) | (cc & 0x3F);
  }
  i += extra + 1;
  return cp;
}

bool IsTamil(uint32_t cp) { return cp >= 0x0B80 && cp <= 0x0BFF; }
bool IsAsciiAlpha(uint32_t cp) {
  return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
}
bool IsAsciiDigit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

void AppendUtf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

// Emits the finished English (Latin) token after stop-word removal + stemming.
void EmitLatin(const std::string& token, std::vector<std::string>& out) {
  if (token.empty()) return;
  bool all_alpha = true;
  for (char c : token) {
    if (!(c >= 'a' && c <= 'z')) {
      all_alpha = false;
      break;
    }
  }
  if (all_alpha) {
    if (IsEnglishStopword(token)) return;
    out.push_back(PorterStem(token));
  } else {
    // pure-digit or mixed alphanumeric: keep as-is (already lowercased)
    out.push_back(token);
  }
}

}  // namespace

std::vector<std::string> Tokenizer::Tokenize(std::string_view text) const {
  std::vector<std::string> terms;

  std::string latin;   // accumulates ASCII alnum (lowercased)
  std::string tamil;   // accumulates Tamil codepoints (NFC deferred to M8)

  auto flush = [&]() {
    if (!latin.empty()) {
      EmitLatin(latin, terms);
      latin.clear();
    }
    if (!tamil.empty()) {
      terms.push_back(tamil);  // Tamil: pass-through for now
      tamil.clear();
    }
  };

  size_t i = 0;
  while (i < text.size()) {
    const uint32_t cp = DecodeUtf8(text, i);
    if (IsAsciiAlpha(cp)) {
      if (!tamil.empty()) flush();
      const uint32_t lower = (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
      latin.push_back(static_cast<char>(lower));
    } else if (IsAsciiDigit(cp)) {
      if (!tamil.empty()) flush();
      latin.push_back(static_cast<char>(cp));
    } else if (IsTamil(cp)) {
      if (!latin.empty()) flush();
      AppendUtf8(tamil, cp);
    } else {
      // delimiter: whitespace, punctuation, danda (U+0964/0965), etc.
      flush();
    }
  }
  flush();
  return terms;
}

}  // namespace vdb
