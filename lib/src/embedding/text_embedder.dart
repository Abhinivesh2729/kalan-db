import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'wordpiece_tokenizer.dart';

/// Pooling strategy applied to the transformer's `last_hidden_state`.
enum Pooling {
  /// Take the `[CLS]` token (first position). Used by bge-* models.
  cls,

  /// Mean over non-padding tokens. Used by e5-* / all-MiniLM models.
  mean,
}

/// On-device text → embedding, mirroring the build-time embedding pipeline so
/// runtime queries land in the same vector space as the indexed passages.
///
/// Defaults are tuned for `bge-small-en-v1.5` (CLS pooling, L2-normalize, a
/// query instruction prefix). Pass [pooling], [queryInstruction] etc. to match
/// a different model (e.g. e5 → [Pooling.mean] + `"query: "`/`"passage: "`).
class TextEmbedder {
  TextEmbedder._(
    this._session,
    this._tokenizer,
    this._outputName, {
    required this.dimension,
    required this.pooling,
    required this.queryInstruction,
    required this.passageInstruction,
    required this.maxSeqLen,
  });

  /// bge-small-en-v1.5 query instruction. Prepended to queries only.
  static const String bgeQueryInstruction =
      'Represent this sentence for searching relevant passages: ';

  final OrtSession _session;
  final WordPieceTokenizer _tokenizer;
  final String? _outputName;

  /// Embedding dimension (384 for bge-small / MiniLM / e5-small).
  final int dimension;
  final Pooling pooling;
  final String queryInstruction;
  final String passageInstruction;
  final int maxSeqLen;

  /// Loads the ONNX model at [modelPath] and the `vocab.txt` at [vocabPath].
  static Future<TextEmbedder> create({
    required String modelPath,
    required String vocabPath,
    int dimension = 384,
    Pooling pooling = Pooling.cls,
    String queryInstruction = bgeQueryInstruction,
    String passageInstruction = '',
    bool doLowerCase = true,
    int maxSeqLen = 256,
  }) async {
    final tokenizer = await WordPieceTokenizer.fromVocabFile(
      vocabPath,
      doLowerCase: doLowerCase,
    );
    final session = await OnnxRuntime().createSession(modelPath);
    final outputName = session.outputNames.isNotEmpty
        ? (session.outputNames.contains('last_hidden_state')
              ? 'last_hidden_state'
              : session.outputNames.first)
        : null;
    return TextEmbedder._(
      session,
      tokenizer,
      outputName,
      dimension: dimension,
      pooling: pooling,
      queryInstruction: queryInstruction,
      passageInstruction: passageInstruction,
      maxSeqLen: maxSeqLen,
    );
  }

  /// Embeds [text] into a unit-length [Float32List] of length [dimension].
  ///
  /// Set [isQuery] for search queries (applies [queryInstruction]); leave it
  /// false for documents/passages (applies [passageInstruction]).
  Future<Float32List> embed(String text, {bool isQuery = true}) async {
    final prefixed = (isQuery ? queryInstruction : passageInstruction) + text;
    final enc = _tokenizer.encode(prefixed, maxSeqLen: maxSeqLen);
    final seqLen = enc.length;
    final shape = [1, seqLen];

    final ids = Int64List.fromList(enc.ids);
    final mask = Int64List.fromList(enc.attentionMask);
    final types = Int64List(seqLen); // all zeros

    final inputIds = await OrtValue.fromList(ids, shape);
    final attentionMask = await OrtValue.fromList(mask, shape);
    final tokenTypeIds = await OrtValue.fromList(types, shape);

    Map<String, OrtValue> outputs;
    try {
      outputs = await _session.run({
        'input_ids': inputIds,
        'attention_mask': attentionMask,
        'token_type_ids': tokenTypeIds,
      });
    } finally {
      await inputIds.dispose();
      await attentionMask.dispose();
      await tokenTypeIds.dispose();
    }

    final outName = _outputName ?? outputs.keys.first;
    final outValue = outputs[outName]!;
    try {
      final flat = (await outValue.asFlattenedList()).cast<num>();
      return _pool(flat, seqLen, enc.attentionMask);
    } finally {
      for (final v in outputs.values) {
        await v.dispose();
      }
    }
  }

  Float32List _pool(List<num> flat, int seqLen, List<int> mask) {
    final out = Float32List(dimension);
    if (pooling == Pooling.cls) {
      // last_hidden_state is [1, seqLen, dim], row-major. CLS = position 0.
      for (var h = 0; h < dimension; h++) {
        out[h] = flat[h].toDouble();
      }
    } else {
      var count = 0;
      for (var t = 0; t < seqLen; t++) {
        if (mask[t] == 0) continue;
        count++;
        final base = t * dimension;
        for (var h = 0; h < dimension; h++) {
          out[h] += flat[base + h].toDouble();
        }
      }
      if (count > 0) {
        for (var h = 0; h < dimension; h++) {
          out[h] /= count;
        }
      }
    }
    _l2Normalize(out);
    return out;
  }

  static void _l2Normalize(Float32List v) {
    var sum = 0.0;
    for (final x in v) {
      sum += x * x;
    }
    final norm = sum > 1e-24 ? 1.0 / math.sqrt(sum) : 0.0;
    for (var i = 0; i < v.length; i++) {
      v[i] *= norm;
    }
  }

  /// Releases the native ONNX session.
  Future<void> dispose() async {
    await _session.close();
  }
}
