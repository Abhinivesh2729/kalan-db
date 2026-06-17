import 'package:flutter_test/flutter_test.dart';
import 'package:vectordb_flutter/vectordb.dart';

/// Oracle ids produced by the HuggingFace `tokenizers` reference (the same
/// tokenizer the Python builder uses) for `bge-small-en-v1.5`. The Dart
/// WordPiece tokenizer must reproduce these exactly so on-device query
/// embeddings match the indexed passages.
const _cases = <String, List<int>>{
  'How do you find the roots of a quadratic equation?': [
    101,
    2129,
    2079,
    2017,
    2424,
    1996,
    6147,
    1997,
    1037,
    17718,
    23671,
    8522,
    1029,
    102,
  ],
  'Represent this sentence for searching relevant passages: Pythagorean theorem':
      [
        101,
        5050,
        2023,
        6251,
        2005,
        6575,
        7882,
        13768,
        1024,
        1052,
        22123,
        3270,
        20255,
        11219,
        9872,
        102,
      ],
  'What is the area of a circle with radius r=5cm?': [
    101,
    2054,
    2003,
    1996,
    2181,
    1997,
    1037,
    4418,
    2007,
    12177,
    1054,
    1027,
    1019,
    27487,
    1029,
    102,
  ],
  'arithmetic progression: a, a+d, a+2d ...': [
    101,
    20204,
    14967,
    1024,
    1037,
    1010,
    1037,
    1009,
    1040,
    1010,
    1037,
    1009,
    14134,
    1012,
    1012,
    1012,
    102,
  ],
  'café & ROSÉ — naïve façade': [101, 7668, 1004, 3123, 1517, 15743, 8508, 102],
  'GCD(12, 18) = 6; LCM = 36.': [
    101,
    1043,
    19797,
    1006,
    2260,
    1010,
    2324,
    1007,
    1027,
    1020,
    1025,
    29215,
    2213,
    1027,
    4029,
    1012,
    102,
  ],
};

void main() {
  late WordPieceTokenizer tok;

  setUpAll(() async {
    tok = await WordPieceTokenizer.fromVocabFile(
      'tools/builder/models/bge-small-en-v1.5/vocab.txt',
    );
  });

  test('special token ids', () {
    expect(tok.padId, 0);
    expect(tok.unkId, 100);
    expect(tok.clsId, 101);
    expect(tok.sepId, 102);
    expect(tok.vocabSize, 30522);
  });

  test('matches HF reference ids', () {
    _cases.forEach((text, expected) {
      final got = tok.encode(text, maxSeqLen: 256).ids;
      expect(got, expected, reason: 'mismatch for: "$text"');
    });
  });

  test('truncation respects maxSeqLen including specials', () {
    final long = List.filled(500, 'mathematics').join(' ');
    final enc = tok.encode(long, maxSeqLen: 128);
    expect(enc.length, 128);
    expect(enc.ids.first, tok.clsId);
    expect(enc.ids.last, tok.sepId);
    expect(enc.attentionMask.every((m) => m == 1), isTrue);
  });
}
