/// Public data models for the VectorDB plugin (PRD §5).
library;

/// Search strategy.
enum SearchMode {
  vectorOnly(0),
  keywordOnly(1),
  hybrid(2);

  const SearchMode(this.value);
  final int value;
}

/// Open-time configuration (PRD §5.1).
class VectorDBConfig {
  final int efSearch;
  final bool verifyChecksum;

  const VectorDBConfig({this.efSearch = 50, this.verifyChecksum = true});
}

/// Metadata pre-filter. Null fields / empty lists mean "no constraint".
class MetadataFilter {
  final String? subject; // 'ENGLISH' | 'TAMIL' | 'MATHS' | 'SCIENCE' | 'SOCIAL'
  final int? grade; // 1-12
  final int? chapter;
  final String? language; // 'EN' | 'TA' | 'BILINGUAL'
  final List<int>? bookIds;

  const MetadataFilter({
    this.subject,
    this.grade,
    this.chapter,
    this.language,
    this.bookIds,
  });
}

/// A document chunk with its text and metadata.
class DocumentChunk {
  final int chunkId;
  final String text;
  final String subject;
  final int grade;
  final int chapter;
  final int page;
  final String language;
  final int bookId;
  final int tokenCount;

  const DocumentChunk({
    required this.chunkId,
    required this.text,
    required this.subject,
    required this.grade,
    required this.chapter,
    required this.page,
    required this.language,
    required this.bookId,
    required this.tokenCount,
  });
}

/// A ranked search result.
class SearchResult {
  final int chunkId;
  final double score; // RRF fused score (ranking)
  final double vectorScore; // raw cosine similarity (0.0-1.0)
  final double bm25Score; // raw BM25 score
  final DocumentChunk chunk;

  const SearchResult({
    required this.chunkId,
    required this.score,
    required this.vectorScore,
    required this.bm25Score,
    required this.chunk,
  });
}

/// Database statistics.
class VectorDBStats {
  final int chunkCount;
  final int vectorDimension;
  final String distanceMetric;
  final int fileSizeBytes;

  const VectorDBStats({
    required this.chunkCount,
    required this.vectorDimension,
    required this.distanceMetric,
    required this.fileSizeBytes,
  });
}

/// Thrown for any native-side failure (open/search/corrupt file, etc.).
class VectorDBException implements Exception {
  final String message;
  const VectorDBException(this.message);
  @override
  String toString() => 'VectorDBException: $message';
}

// ---- Enum <-> string/int mappings (mirror the C++ enums) --------------------

const Map<String, int> kSubjectToInt = {
  'ENGLISH': 0,
  'TAMIL': 1,
  'MATHS': 2,
  'SCIENCE': 3,
  'SOCIAL': 4,
  'OTHER': 255,
};
const Map<int, String> kIntToSubject = {
  0: 'ENGLISH',
  1: 'TAMIL',
  2: 'MATHS',
  3: 'SCIENCE',
  4: 'SOCIAL',
  255: 'OTHER',
};

const Map<String, int> kLanguageToInt = {'EN': 0, 'TA': 1, 'BILINGUAL': 2};
const Map<int, String> kIntToLanguage = {0: 'EN', 1: 'TA', 2: 'BILINGUAL'};

const Map<int, String> kIntToDistance = {0: 'cosine', 1: 'dot', 2: 'l2'};

String subjectName(int v) => kIntToSubject[v] ?? 'OTHER';
String languageName(int v) => kIntToLanguage[v] ?? 'EN';
