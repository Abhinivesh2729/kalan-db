#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "tokenizer/porter_stemmer.h"
#include "tokenizer/tokenizer.h"

using namespace vdb;

TEST(Porter, KnownStems) {
  // Classic Porter examples.
  EXPECT_EQ(PorterStem("caresses"), "caress");
  EXPECT_EQ(PorterStem("ponies"), "poni");
  EXPECT_EQ(PorterStem("cats"), "cat");
  EXPECT_EQ(PorterStem("running"), "run");
  EXPECT_EQ(PorterStem("relational"), "relat");
  EXPECT_EQ(PorterStem("conditional"), "condit");
  EXPECT_EQ(PorterStem("rational"), "ration");
  EXPECT_EQ(PorterStem("happy"), "happi");
  EXPECT_EQ(PorterStem("nationalization"), "nation");
  // Short words unchanged.
  EXPECT_EQ(PorterStem("be"), "be");
  EXPECT_EQ(PorterStem("by"), "by");
}

TEST(Tokenizer, EnglishPipeline) {
  Tokenizer tok;
  // Lowercase, drop stopwords (is/the/of), stem the rest.
  auto terms = tok.Tokenize("The mitochondria IS the powerhouse of the Cell.");
  // "the","is","of" removed; "mitochondria","powerhouse","cell" stemmed.
  std::vector<std::string> expected = {"mitochondria", "powerhous", "cell"};
  EXPECT_EQ(terms, expected);
}

TEST(Tokenizer, PunctuationAndDigits) {
  Tokenizer tok;
  auto terms = tok.Tokenize("Photosynthesis: 6CO2 + 6H2O -> glucose!");
  // ':' '+' '->' '!' are delimiters; digits/mixed kept; words stemmed.
  ASSERT_FALSE(terms.empty());
  EXPECT_EQ(terms.front(), "photosynthesi");
  // mixed-alnum tokens kept verbatim (lowercased)
  EXPECT_NE(std::find(terms.begin(), terms.end(), "6co2"), terms.end());
  EXPECT_NE(std::find(terms.begin(), terms.end(), "6h2o"), terms.end());
  EXPECT_NE(std::find(terms.begin(), terms.end(), "glucos"), terms.end());
}

TEST(Tokenizer, HandlesNonLatinAndMalformedUtf8) {
  Tokenizer tok;
  // Tamil word passes through as one token; must not crash.
  auto terms = tok.Tokenize("hello \xE0\xAE\xA4\xE0\xAE\xAE\xE0\xAE\xBF\xE0\xAE\xB4\xE0\xAF\x8D world");
  EXPECT_GE(terms.size(), 2u);
  // Truncated UTF-8 byte must not crash or hang.
  EXPECT_NO_THROW(tok.Tokenize("bad\xE0\xAE"));
}
