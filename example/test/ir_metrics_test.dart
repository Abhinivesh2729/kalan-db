import 'package:flutter_test/flutter_test.dart';
import 'package:vectordb_flutter_example/ir_metrics.dart';

void main() {
  // qrels: chunk 1 highly relevant (2), chunk 3 relevant (1), chunk 7 relevant.
  const qrels = {1: 2, 3: 1, 7: 1};

  test('perfect ranking', () {
    final m = IrMetrics.evaluate([1, 3, 7, 9, 11], qrels);
    expect(m.precisionAt5, closeTo(3 / 5, 1e-9));
    expect(m.recallAt10, closeTo(1.0, 1e-9)); // all 3 relevant retrieved
    expect(m.reciprocalRank, closeTo(1.0, 1e-9)); // first hit at rank 1
    expect(m.ndcgAt10, closeTo(1.0, 1e-9)); // ideal order
  });

  test('first relevant at rank 3', () {
    final m = IrMetrics.evaluate([2, 4, 1, 6, 8], qrels);
    expect(m.reciprocalRank, closeTo(1 / 3, 1e-9));
    expect(m.precisionAt5, closeTo(1 / 5, 1e-9));
    expect(m.recallAt10, closeTo(1 / 3, 1e-9)); // 1 of 3 relevant
  });

  test('no relevant retrieved', () {
    final m = IrMetrics.evaluate([2, 4, 6, 8, 10], qrels);
    expect(m.reciprocalRank, 0);
    expect(m.precisionAt5, 0);
    expect(m.recallAt10, 0);
    expect(m.ndcgAt10, 0);
  });

  test('summary aggregates means', () {
    final s = MetricSummary([
      IrMetrics.evaluate([1, 3, 7], qrels),
      IrMetrics.evaluate([2, 1, 3], qrels),
    ]);
    expect(s.count, 2);
    expect(s.mrr, closeTo((1.0 + 0.5) / 2, 1e-9));
  });
}
