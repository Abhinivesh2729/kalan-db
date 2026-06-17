import 'dart:math' as math;

/// Information-retrieval metrics computed against graded relevance judgments
/// (qrels). Grades: 0 = irrelevant, 1 = relevant, 2 = highly relevant.
class IrMetrics {
  /// [ranked] is the list of chunk ids returned by a search, best first.
  /// [qrels] maps chunkId -> grade (only entries with grade > 0 are relevant).
  IrMetrics.evaluate(List<int> ranked, Map<int, int> qrels)
    : precisionAt5 = _precisionAtK(ranked, qrels, 5),
      recallAt10 = _recallAtK(ranked, qrels, 10),
      ndcgAt10 = _ndcgAtK(ranked, qrels, 10),
      reciprocalRank = _reciprocalRank(ranked, qrels);

  final double precisionAt5;
  final double recallAt10;
  final double ndcgAt10;
  final double reciprocalRank;

  static double _precisionAtK(List<int> ranked, Map<int, int> qrels, int k) {
    final n = math.min(k, ranked.length);
    if (n == 0) return 0;
    var hits = 0;
    for (var i = 0; i < n; i++) {
      if ((qrels[ranked[i]] ?? 0) > 0) hits++;
    }
    return hits / k;
  }

  static double _recallAtK(List<int> ranked, Map<int, int> qrels, int k) {
    final total = qrels.values.where((g) => g > 0).length;
    if (total == 0) return 0;
    final n = math.min(k, ranked.length);
    var hits = 0;
    for (var i = 0; i < n; i++) {
      if ((qrels[ranked[i]] ?? 0) > 0) hits++;
    }
    return hits / total;
  }

  static double _ndcgAtK(List<int> ranked, Map<int, int> qrels, int k) {
    final n = math.min(k, ranked.length);
    var dcg = 0.0;
    for (var i = 0; i < n; i++) {
      final g = qrels[ranked[i]] ?? 0;
      if (g > 0) dcg += (math.pow(2, g) - 1) / (math.log(i + 2) / math.ln2);
    }
    final ideal = qrels.values.where((g) => g > 0).toList()
      ..sort((a, b) => b - a);
    var idcg = 0.0;
    for (var i = 0; i < math.min(k, ideal.length); i++) {
      idcg += (math.pow(2, ideal[i]) - 1) / (math.log(i + 2) / math.ln2);
    }
    return idcg == 0 ? 0 : dcg / idcg;
  }

  static double _reciprocalRank(List<int> ranked, Map<int, int> qrels) {
    for (var i = 0; i < ranked.length; i++) {
      if ((qrels[ranked[i]] ?? 0) > 0) return 1.0 / (i + 1);
    }
    return 0;
  }
}

/// Aggregates per-query [IrMetrics] into means.
class MetricSummary {
  MetricSummary(List<IrMetrics> all)
    : count = all.length,
      meanPrecisionAt5 = _mean(all.map((m) => m.precisionAt5)),
      meanRecallAt10 = _mean(all.map((m) => m.recallAt10)),
      meanNdcgAt10 = _mean(all.map((m) => m.ndcgAt10)),
      mrr = _mean(all.map((m) => m.reciprocalRank));

  final int count;
  final double meanPrecisionAt5;
  final double meanRecallAt10;
  final double meanNdcgAt10;
  final double mrr;

  static double _mean(Iterable<double> xs) {
    if (xs.isEmpty) return 0;
    return xs.reduce((a, b) => a + b) / xs.length;
  }
}

/// Simple latency stats (milliseconds).
class LatencyStats {
  LatencyStats(List<double> samplesMs)
    : median = _percentile(samplesMs, 0.50),
      p95 = _percentile(samplesMs, 0.95),
      mean = samplesMs.isEmpty
          ? 0
          : samplesMs.reduce((a, b) => a + b) / samplesMs.length;

  final double median;
  final double p95;
  final double mean;

  static double _percentile(List<double> xs, double p) {
    if (xs.isEmpty) return 0;
    final sorted = [...xs]..sort();
    final idx = (p * (sorted.length - 1)).round();
    return sorted[idx];
  }
}
