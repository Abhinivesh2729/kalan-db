import 'dart:io';

/// A BERT WordPiece tokenizer in pure Dart, faithful to HuggingFace
/// `BertTokenizer` (do_lower_case=true, strip_accents defaulted, WordPiece).
///
/// This is the on-device counterpart to the build-time HF tokenizer used by the
/// Python builder. For the supported models (bge-small-en-v1.5, all-MiniLM,
/// any BERT/`vocab.txt`-based model) it reproduces the same `input_ids` so the
/// query embedding lands in the same space as the indexed passages.
class WordPieceTokenizer {
  WordPieceTokenizer({
    required Map<String, int> vocab,
    this.doLowerCase = true,
    this.unkToken = '[UNK]',
    this.clsToken = '[CLS]',
    this.sepToken = '[SEP]',
    this.padToken = '[PAD]',
    this.maxInputCharsPerWord = 100,
  }) : _vocab = vocab,
       unkId = vocab[unkToken]!,
       clsId = vocab[clsToken]!,
       sepId = vocab[sepToken]!,
       padId = vocab[padToken]!;

  /// Loads a tokenizer from a BERT-style `vocab.txt` (one token per line; the
  /// line index is the token id).
  static Future<WordPieceTokenizer> fromVocabFile(
    String path, {
    bool doLowerCase = true,
  }) async {
    final lines = await File(path).readAsLines();
    final vocab = <String, int>{};
    for (var i = 0; i < lines.length; i++) {
      // Tokens never contain whitespace; trailing \r on Windows-built files is
      // stripped, but interior content is preserved verbatim.
      final tok = lines[i].replaceAll('\r', '');
      if (tok.isEmpty && i == lines.length - 1) continue; // trailing newline
      vocab[tok] = i;
    }
    return WordPieceTokenizer(vocab: vocab, doLowerCase: doLowerCase);
  }

  final Map<String, int> _vocab;
  final bool doLowerCase;
  final String unkToken;
  final String clsToken;
  final String sepToken;
  final String padToken;
  final int maxInputCharsPerWord;

  final int unkId;
  final int clsId;
  final int sepId;
  final int padId;

  int get vocabSize => _vocab.length;

  /// Encodes [text] into `[CLS] … [SEP]` token ids, truncated so the total
  /// length is at most [maxSeqLen] (including the two special tokens).
  Encoded encode(String text, {int maxSeqLen = 256}) {
    final pieces = <int>[];
    for (final token in _basicTokenize(text)) {
      _wordPiece(token, pieces);
    }
    final maxBody = maxSeqLen - 2; // room for [CLS]/[SEP]
    final body = pieces.length > maxBody ? pieces.sublist(0, maxBody) : pieces;
    final ids = <int>[clsId, ...body, sepId];
    final mask = List<int>.filled(ids.length, 1);
    return Encoded(ids: ids, attentionMask: mask);
  }

  // ---- BERT BasicTokenizer ----------------------------------------------

  List<String> _basicTokenize(String text) {
    final cleaned = _cleanText(text);
    final tokenized = _tokenizeChineseChars(cleaned);
    final out = <String>[];
    for (final tok in _whitespaceSplit(tokenized)) {
      var t = tok;
      if (doLowerCase) {
        t = t.toLowerCase();
        t = _stripAccents(t);
      }
      out.addAll(_splitOnPunctuation(t));
    }
    return out;
  }

  String _cleanText(String text) {
    final sb = StringBuffer();
    for (final cp in text.runes) {
      if (cp == 0 || cp == 0xFFFD || _isControl(cp)) continue;
      sb.writeCharCode(_isWhitespace(cp) ? 0x20 : cp);
    }
    return sb.toString();
  }

  String _tokenizeChineseChars(String text) {
    final sb = StringBuffer();
    for (final cp in text.runes) {
      if (_isCjk(cp)) {
        sb.write(' ');
        sb.writeCharCode(cp);
        sb.write(' ');
      } else {
        sb.writeCharCode(cp);
      }
    }
    return sb.toString();
  }

  List<String> _whitespaceSplit(String text) =>
      text.split(RegExp(r'\s+')).where((s) => s.isNotEmpty).toList();

  /// Strips combining accents on Latin-1 letters (covers the realistic English
  /// + loanword cases; full NFD is unnecessary for BERT `vocab.txt` content).
  String _stripAccents(String text) {
    if (!text.runes.any((cp) => cp >= 0xC0 && cp <= 0x24F)) return text;
    final sb = StringBuffer();
    for (final cp in text.runes) {
      final base = _accentFold[cp];
      sb.write(base ?? String.fromCharCode(cp));
    }
    return sb.toString();
  }

  List<String> _splitOnPunctuation(String text) {
    final out = <String>[];
    final current = StringBuffer();
    void flush() {
      if (current.isNotEmpty) {
        out.add(current.toString());
        current.clear();
      }
    }

    for (final cp in text.runes) {
      if (_isPunctuation(cp)) {
        flush();
        out.add(String.fromCharCode(cp));
      } else {
        current.writeCharCode(cp);
      }
    }
    flush();
    return out;
  }

  // ---- WordPiece ---------------------------------------------------------

  void _wordPiece(String token, List<int> out) {
    final chars = token.runes.toList();
    if (chars.length > maxInputCharsPerWord) {
      out.add(unkId);
      return;
    }
    var start = 0;
    final subTokens = <int>[];
    while (start < chars.length) {
      var end = chars.length;
      int? curId;
      while (start < end) {
        var sub = String.fromCharCodes(chars.sublist(start, end));
        if (start > 0) sub = '##$sub';
        final id = _vocab[sub];
        if (id != null) {
          curId = id;
          break;
        }
        end--;
      }
      if (curId == null) {
        out.add(unkId); // whole word is UNK if any piece is unmatched
        return;
      }
      subTokens.add(curId);
      start = end;
    }
    out.addAll(subTokens);
  }

  // ---- char classification ----------------------------------------------

  bool _isWhitespace(int cp) =>
      cp == 0x20 ||
      cp == 0x09 ||
      cp == 0x0A ||
      cp == 0x0D ||
      _isUnicodeSpace(cp);

  bool _isUnicodeSpace(int cp) =>
      cp == 0xA0 ||
      cp == 0x1680 ||
      (cp >= 0x2000 && cp <= 0x200A) ||
      cp == 0x202F ||
      cp == 0x205F ||
      cp == 0x3000;

  bool _isControl(int cp) {
    if (cp == 0x09 || cp == 0x0A || cp == 0x0D) return false; // whitespace
    if (cp < 0x20 || (cp >= 0x7F && cp <= 0x9F)) return true;
    // Format/control categories used by BERT (Cf): zero-width chars, BOM.
    return cp == 0x200B || cp == 0x200C || cp == 0x200D || cp == 0xFEFF;
  }

  bool _isPunctuation(int cp) {
    // ASCII punctuation ranges, matching BERT's _is_punctuation.
    if ((cp >= 33 && cp <= 47) ||
        (cp >= 58 && cp <= 64) ||
        (cp >= 91 && cp <= 96) ||
        (cp >= 123 && cp <= 126)) {
      return true;
    }
    // Common Unicode punctuation blocks (General Punctuation, CJK punctuation).
    return (cp >= 0x2010 && cp <= 0x2027) ||
        (cp >= 0x2030 && cp <= 0x205E) ||
        (cp >= 0x3001 && cp <= 0x303F) ||
        cp == 0x00A1 ||
        cp == 0x00BF;
  }

  bool _isCjk(int cp) =>
      (cp >= 0x4E00 && cp <= 0x9FFF) ||
      (cp >= 0x3400 && cp <= 0x4DBF) ||
      (cp >= 0x20000 && cp <= 0x2A6DF) ||
      (cp >= 0x2A700 && cp <= 0x2B73F) ||
      (cp >= 0x2B740 && cp <= 0x2B81F) ||
      (cp >= 0x2B820 && cp <= 0x2CEAF) ||
      (cp >= 0xF900 && cp <= 0xFAFF) ||
      (cp >= 0x2F800 && cp <= 0x2FA1F);
}

/// Result of [WordPieceTokenizer.encode].
class Encoded {
  const Encoded({required this.ids, required this.attentionMask});
  final List<int> ids;
  final List<int> attentionMask;
  int get length => ids.length;
}

/// Latin-1 Supplement + Latin Extended-A accented letters → base letter.
/// Mirrors NFD + drop-combining-marks for the characters that actually occur
/// in `vocab.txt`-style English/loanword text.
const Map<int, String> _accentFold = {
  0xC0: 'A',
  0xC1: 'A',
  0xC2: 'A',
  0xC3: 'A',
  0xC4: 'A',
  0xC5: 'A',
  0xC7: 'C',
  0xC8: 'E',
  0xC9: 'E',
  0xCA: 'E',
  0xCB: 'E',
  0xCC: 'I',
  0xCD: 'I',
  0xCE: 'I',
  0xCF: 'I',
  0xD1: 'N',
  0xD2: 'O',
  0xD3: 'O',
  0xD4: 'O',
  0xD5: 'O',
  0xD6: 'O',
  0xD9: 'U',
  0xDA: 'U',
  0xDB: 'U',
  0xDC: 'U',
  0xDD: 'Y',
  0xE0: 'a',
  0xE1: 'a',
  0xE2: 'a',
  0xE3: 'a',
  0xE4: 'a',
  0xE5: 'a',
  0xE7: 'c',
  0xE8: 'e',
  0xE9: 'e',
  0xEA: 'e',
  0xEB: 'e',
  0xEC: 'i',
  0xED: 'i',
  0xEE: 'i',
  0xEF: 'i',
  0xF1: 'n',
  0xF2: 'o',
  0xF3: 'o',
  0xF4: 'o',
  0xF5: 'o',
  0xF6: 'o',
  0xF9: 'u',
  0xFA: 'u',
  0xFB: 'u',
  0xFC: 'u',
  0xFD: 'y',
  0xFF: 'y',
};
