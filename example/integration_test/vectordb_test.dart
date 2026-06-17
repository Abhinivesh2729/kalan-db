// Flutter integration tests, run on the physical device via:
//   flutter test integration_test -d <device-id>
// (PRD §10.3). Loads the bundled .vdb + bge int8 model, embeds queries
// ON-DEVICE at runtime, and exercises the public API end-to-end.

import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path_provider/path_provider.dart';
import 'package:vectordb_flutter/vectordb.dart';

Future<String> _prepare(String asset, String name) async {
  final dir = await getApplicationDocumentsDirectory();
  final path = '${dir.path}/$name';
  final data = await rootBundle.load(asset);
  await File(path).writeAsBytes(data.buffer.asUint8List(), flush: true);
  return path;
}

Future<EmbeddedVectorDB> _openEdb() async {
  return EmbeddedVectorDB.open(
    dbPath: await _prepare('assets/textbooks.vdb', 'it_textbooks.vdb'),
    modelPath: await _prepare(
      'assets/models/bge-small-en-v1.5/model_quantized.onnx',
      'it_model.onnx',
    ),
    vocabPath: await _prepare(
      'assets/models/bge-small-en-v1.5/vocab.txt',
      'it_vocab.txt',
    ),
  );
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test('open reports stats', () async {
    final edb = await _openEdb();
    expect(edb.db.stats.chunkCount, greaterThan(0));
    expect(edb.db.stats.vectorDimension, 384);
    await edb.close();
  });

  test('on-device embedding produces a normalized 384-vector', () async {
    final edb = await _openEdb();
    final v = await edb.embedder.embed('quadratic equation', isQuery: true);
    expect(v.length, 384);
    var norm = 0.0;
    for (final x in v) {
      norm += x * x;
    }
    expect(norm, closeTo(1.0, 1e-3)); // L2-normalized
    await edb.close();
  });

  test('keyword search returns results', () async {
    final edb = await _openEdb();
    final r = await edb.db.keywordSearch('function', topK: 5);
    expect(r, isNotEmpty);
    expect(r.first.bm25Score, greaterThan(0));
    await edb.close();
  });

  test('runtime-embedded vector and hybrid search return results', () async {
    final edb = await _openEdb();
    final v = await edb.search(
      'roots of a quadratic equation',
      topK: 5,
      mode: SearchMode.vectorOnly,
    );
    expect(v, isNotEmpty);
    expect(v.first.vectorScore, greaterThan(0.5));

    final h = await edb.search(
      'roots of a quadratic equation',
      topK: 5,
      mode: SearchMode.hybrid,
    );
    expect(h, isNotEmpty);
    await edb.close();
  });

  test('embedding-space consistency: a chunk retrieves itself', () async {
    // Embed a chunk's own text as a "query" and confirm it ranks #1 — proves
    // build-time (passage) and runtime (query) embeddings share one space.
    final edb = await _openEdb();
    final chunk = (await edb.db.search(
      await edb.embedder.embed('quadratic equation roots', isQuery: true),
      topK: 1,
      mode: SearchMode.vectorOnly,
    )).first;
    final self = await edb.db.search(
      await edb.embedder.embed(chunk.chunk.text, isQuery: false),
      topK: 1,
      mode: SearchMode.vectorOnly,
    );
    expect(self.first.chunkId, chunk.chunkId);
    expect(self.first.vectorScore, greaterThan(0.9));
    await edb.close();
  });

  test('metadata filter restricts to subject', () async {
    final edb = await _openEdb();
    final r = await edb.search(
      'area of a circle',
      topK: 5,
      mode: SearchMode.vectorOnly,
      filter: const MetadataFilter(subject: 'MATHS', grade: 10),
    );
    expect(r, isNotEmpty);
    for (final row in r) {
      expect(row.chunk.subject, 'MATHS');
      expect(row.chunk.grade, 10);
    }
    await edb.close();
  });

  test('corrupted file throws VectorDBException', () async {
    final dir = await getApplicationDocumentsDirectory();
    final path = '${dir.path}/corrupt.vdb';
    final data = await rootBundle.load('assets/textbooks.vdb');
    final bytes = data.buffer.asUint8List().sublist(0);
    bytes[100] ^= 0xFF; // flip a body byte -> checksum mismatch
    await File(path).writeAsBytes(bytes, flush: true);
    expect(() => VectorDB.open(path), throwsA(isA<VectorDBException>()));
  });
}
