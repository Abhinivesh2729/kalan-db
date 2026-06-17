// On-device KPI harness (PRD §8/§9). Measures retrieval quality
// (Precision@5, Recall@10, NDCG@10, MRR) per search mode against Gemini-graded
// qrels, plus real on-device latency (model load, embed, search). Run with:
//   flutter test integration_test/benchmark_test.dart -d <device-id>
// The full markdown report is printed to the test log and written to the app
// documents dir as benchmark_report.md / .json.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:path_provider/path_provider.dart';
import 'package:vectordb_flutter/vectordb.dart';
import 'package:vectordb_flutter_example/ir_metrics.dart';

Future<String> _prepare(String asset, String name) async {
  final dir = await getApplicationDocumentsDirectory();
  final path = '${dir.path}/$name';
  final data = await rootBundle.load(asset);
  await File(path).writeAsBytes(data.buffer.asUint8List(), flush: true);
  return path;
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test(
    'retrieval KPIs + latency benchmark',
    () async {
      // ---- Load (timed) ----
      final dbPath = await _prepare('assets/textbooks.vdb', 'bm_textbooks.vdb');
      final modelPath = await _prepare(
        'assets/models/bge-small-en-v1.5/model_quantized.onnx',
        'bm_model.onnx',
      );
      final vocabPath = await _prepare(
        'assets/models/bge-small-en-v1.5/vocab.txt',
        'bm_vocab.txt',
      );

      final loadSw = Stopwatch()..start();
      final edb = await EmbeddedVectorDB.open(
        dbPath: dbPath,
        modelPath: modelPath,
        vocabPath: vocabPath,
      );
      final loadMs = loadSw.elapsedMicroseconds / 1000.0;

      final modelBytes = await File(modelPath).length();
      final vdbBytes = await File(dbPath).length();

      // ---- Eval set + qrels ----
      final queries =
          (jsonDecode(
                    await rootBundle.loadString(
                      'assets/eval/eval_queries.json',
                    ),
                  )
                  as Map<String, dynamic>)['queries']
              as List;
      final qrelsRaw =
          (jsonDecode(await rootBundle.loadString('assets/eval/qrels.json'))
                  as Map<String, dynamic>)['qrels']
              as Map<String, dynamic>;
      final qrels = <String, Map<int, int>>{};
      qrelsRaw.forEach((qid, m) {
        qrels[qid] = (m as Map<String, dynamic>).map(
          (cid, g) => MapEntry(int.parse(cid), g as int),
        );
      });

      final modes = {
        'vector': SearchMode.vectorOnly,
        'keyword': SearchMode.keywordOnly,
        'hybrid': SearchMode.hybrid,
      };
      final perMode = {for (final k in modes.keys) k: <IrMetrics>[]};
      final embedSamples = <double>[];
      final searchSamples = {for (final k in modes.keys) k: <double>[]};

      var evaluated = 0;
      for (final q in queries) {
        final qid = q['id'] as String;
        final text = q['text'] as String;
        final rel = qrels[qid] ?? const {};
        if (rel.isEmpty) {
          continue; // no relevant docs -> skip (e.g. off-syllabus)
        }
        evaluated++;

        final embedSw = Stopwatch()..start();
        final vec = await edb.embedder.embed(text, isQuery: true);
        embedSamples.add(embedSw.elapsedMicroseconds / 1000.0);

        for (final entry in modes.entries) {
          final needVec = entry.value != SearchMode.keywordOnly;
          final sw = Stopwatch()..start();
          final results = await edb.db.search(
            needVec ? vec : null,
            queryText: text,
            topK: 10,
            mode: entry.value,
            alpha: 0.7,
          );
          searchSamples[entry.key]!.add(sw.elapsedMicroseconds / 1000.0);
          final ranked = results.map((r) => r.chunkId).toList();
          perMode[entry.key]!.add(IrMetrics.evaluate(ranked, rel));
        }
      }

      final summaries = {
        for (final k in modes.keys) k: MetricSummary(perMode[k]!),
      };
      final embedLat = LatencyStats(embedSamples);
      final searchLat = {
        for (final k in modes.keys) k: LatencyStats(searchSamples[k]!),
      };

      // ---- Report ----
      final md = StringBuffer()
        ..writeln('# VectorDB on-device benchmark')
        ..writeln()
        ..writeln(
          '- Corpus chunks: ${edb.db.stats.chunkCount}, '
          'dim ${edb.db.stats.vectorDimension}, ${edb.db.stats.distanceMetric}',
        )
        ..writeln(
          '- Embedding model: bge-small-en-v1.5 int8 '
          '(${(modelBytes / 1e6).toStringAsFixed(1)} MB)',
        )
        ..writeln('- .vdb size: ${(vdbBytes / 1e6).toStringAsFixed(2)} MB')
        ..writeln('- Eval queries with qrels: $evaluated / ${queries.length}')
        ..writeln('- Model+DB load (cold): ${loadMs.toStringAsFixed(1)} ms')
        ..writeln()
        ..writeln('## Retrieval quality (mean over $evaluated queries)')
        ..writeln()
        ..writeln('| mode | P@5 | R@10 | NDCG@10 | MRR |')
        ..writeln('|------|-----|------|---------|-----|');
      for (final k in modes.keys) {
        final s = summaries[k]!;
        md.writeln(
          '| $k | ${s.meanPrecisionAt5.toStringAsFixed(3)} | '
          '${s.meanRecallAt10.toStringAsFixed(3)} | '
          '${s.meanNdcgAt10.toStringAsFixed(3)} | ${s.mrr.toStringAsFixed(3)} |',
        );
      }
      md
        ..writeln()
        ..writeln('## Latency (ms)')
        ..writeln()
        ..writeln('| stage | median | p95 | mean |')
        ..writeln('|-------|--------|-----|------|')
        ..writeln(
          '| embed (query) | ${embedLat.median.toStringAsFixed(2)} | '
          '${embedLat.p95.toStringAsFixed(2)} | ${embedLat.mean.toStringAsFixed(2)} |',
        );
      for (final k in modes.keys) {
        final l = searchLat[k]!;
        md.writeln(
          '| search ($k) | ${l.median.toStringAsFixed(3)} | '
          '${l.p95.toStringAsFixed(3)} | ${l.mean.toStringAsFixed(3)} |',
        );
      }
      md.writeln(
        '| end-to-end (embed+hybrid) | '
        '${(embedLat.median + searchLat['hybrid']!.median).toStringAsFixed(2)} | '
        '— | — |',
      );

      final report = md.toString();
      // ignore: avoid_print
      print('\n$report\n');

      final dir = await getApplicationDocumentsDirectory();
      await File('${dir.path}/benchmark_report.md').writeAsString(report);
      await File('${dir.path}/benchmark_report.json').writeAsString(
        jsonEncode({
          'chunks': edb.db.stats.chunkCount,
          'modelBytes': modelBytes,
          'vdbBytes': vdbBytes,
          'loadMs': loadMs,
          'evaluated': evaluated,
          'quality': {
            for (final k in modes.keys)
              k: {
                'p@5': summaries[k]!.meanPrecisionAt5,
                'r@10': summaries[k]!.meanRecallAt10,
                'ndcg@10': summaries[k]!.meanNdcgAt10,
                'mrr': summaries[k]!.mrr,
              },
          },
          'latencyMs': {
            'embed': {'median': embedLat.median, 'p95': embedLat.p95},
            for (final k in modes.keys)
              'search_$k': {
                'median': searchLat[k]!.median,
                'p95': searchLat[k]!.p95,
              },
          },
        }),
      );

      // ---- Sanity assertions (loose; the report is the real deliverable) ----
      expect(evaluated, greaterThan(10));
      expect(summaries['hybrid']!.mrr, greaterThan(0.5));
      expect(summaries['hybrid']!.meanPrecisionAt5, greaterThan(0.4));
      // Hybrid should not be worse than keyword-only on ranking quality.
      expect(
        summaries['hybrid']!.meanNdcgAt10,
        greaterThanOrEqualTo(summaries['keyword']!.meanNdcgAt10 - 0.05),
      );
      expect(
        searchLat['hybrid']!.median,
        lessThan(40.0),
      ); // PRD §8 hybrid target

      await edb.close();
    },
    timeout: const Timeout(Duration(minutes: 5)),
  );
}
