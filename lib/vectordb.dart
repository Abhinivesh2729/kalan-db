/// VectorDB — embedded hybrid (vector + keyword) search engine for Android.
///
/// Public Dart API (PRD §5). Idiomatic async/await, typed results, no raw
/// pointers exposed.
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'dart:typed_data';

import 'src/bindings.dart';
import 'src/embedding/text_embedder.dart';
import 'src/models.dart';

export 'src/embedding/text_embedder.dart' show TextEmbedder, Pooling;
export 'src/embedding/wordpiece_tokenizer.dart'
    show WordPieceTokenizer, Encoded;
export 'src/models.dart';

/// A handle to an open, read-only `.vdb` database.
class VectorDB {
  VectorDB._(this._db);

  Pointer<Void> _db;
  bool _closed = false;

  /// Opens a pre-built `.vdb` file at [path]. Validates header + checksum.
  /// Throws [VectorDBException] on failure.
  static Future<VectorDB> open(String path, {VectorDBConfig? config}) async {
    final cfg = config ?? const VectorDBConfig();
    final pathPtr = path.toNativeUtf8(allocator: malloc);
    final cfgPtr = malloc<VDBConfig>();
    cfgPtr.ref
      ..efSearch = cfg.efSearch
      ..verifyChecksum = cfg.verifyChecksum ? 1 : 0;
    try {
      final db = bindings.open(pathPtr, cfgPtr);
      if (db == nullptr) {
        throw const VectorDBException('failed to allocate database handle');
      }
      if (bindings.isOpen(db) == 0) {
        final msg = bindings.lastError(db).toDartString();
        bindings.close(db);
        throw VectorDBException(msg.isEmpty ? 'failed to open database' : msg);
      }
      return VectorDB._(db);
    } finally {
      malloc.free(pathPtr);
      malloc.free(cfgPtr);
    }
  }

  void _ensureOpen() {
    if (_closed) throw const VectorDBException('database is closed');
  }

  /// Hybrid search (default). At least one of [queryVector] / [queryText]
  /// must be provided.
  Future<List<SearchResult>> search(
    List<double>? queryVector, {
    String? queryText,
    int topK = 10,
    SearchMode mode = SearchMode.hybrid,
    double alpha = 0.7,
    MetadataFilter? filter,
  }) async {
    _ensureOpen();
    if (queryVector == null && (queryText == null || queryText.isEmpty)) {
      throw const VectorDBException(
        'at least one of queryVector or queryText must be provided',
      );
    }

    Pointer<Float> vecPtr = nullptr;
    Pointer<Utf8> textPtr = nullptr;
    Pointer<VDBFilter> filterPtr = nullptr;
    Pointer<Uint8> bookIdsPtr = nullptr;

    try {
      int vecDim = 0;
      if (queryVector != null) {
        vecDim = queryVector.length;
        vecPtr = malloc<Float>(vecDim);
        final fl = vecPtr.asTypedList(vecDim);
        for (int i = 0; i < vecDim; i++) {
          fl[i] = queryVector[i];
        }
      }
      if (queryText != null && queryText.isNotEmpty) {
        textPtr = queryText.toNativeUtf8(allocator: malloc);
      }
      if (filter != null) {
        filterPtr = malloc<VDBFilter>();
        final f = filterPtr.ref;
        f.subject = filter.subject != null
            ? (kSubjectToInt[filter.subject!] ?? -1)
            : -1;
        f.grade = filter.grade ?? -1;
        f.chapter = filter.chapter ?? -1;
        f.language = filter.language != null
            ? (kLanguageToInt[filter.language!] ?? -1)
            : -1;
        if (filter.bookIds != null && filter.bookIds!.isNotEmpty) {
          bookIdsPtr = malloc<Uint8>(filter.bookIds!.length);
          final list = bookIdsPtr.asTypedList(filter.bookIds!.length);
          for (int i = 0; i < filter.bookIds!.length; i++) {
            list[i] = filter.bookIds![i] & 0xFF;
          }
          f.bookIds = bookIdsPtr;
          f.bookIdsCount = filter.bookIds!.length;
        } else {
          f.bookIds = nullptr;
          f.bookIdsCount = 0;
        }
      }

      final rs = bindings.search(
        _db,
        vecPtr,
        vecDim,
        textPtr,
        topK,
        mode.value,
        alpha,
        filterPtr,
      );
      if (rs == nullptr) {
        final msg = bindings.lastError(_db).toDartString();
        throw VectorDBException(msg.isEmpty ? 'search failed' : msg);
      }
      try {
        final count = bindings.resultsCount(rs);
        final results = <SearchResult>[];
        for (int i = 0; i < count; i++) {
          final r = bindings.resultsGet(rs, i).ref;
          results.add(
            SearchResult(
              chunkId: r.chunkId,
              score: r.score,
              vectorScore: r.vectorScore,
              bm25Score: r.bm25Score,
              chunk: DocumentChunk(
                chunkId: r.chunkId,
                text: r.text == nullptr ? '' : r.text.toDartString(),
                subject: subjectName(r.subject),
                grade: r.grade,
                chapter: r.chapter,
                page: r.page,
                language: languageName(r.language),
                bookId: r.bookId,
                tokenCount: 0,
              ),
            ),
          );
        }
        return results;
      } finally {
        bindings.resultsFree(rs);
      }
    } finally {
      if (vecPtr != nullptr) malloc.free(vecPtr);
      if (textPtr != nullptr) malloc.free(textPtr);
      if (bookIdsPtr != nullptr) malloc.free(bookIdsPtr);
      if (filterPtr != nullptr) malloc.free(filterPtr);
    }
  }

  /// Convenience: keyword-only search without a query vector.
  Future<List<SearchResult>> keywordSearch(
    String query, {
    int topK = 10,
    MetadataFilter? filter,
  }) {
    return search(
      null,
      queryText: query,
      topK: topK,
      mode: SearchMode.keywordOnly,
      filter: filter,
    );
  }

  /// Fetches a single chunk by id. Returns null if not found.
  Future<DocumentChunk?> getChunk(int chunkId) async {
    _ensureOpen();
    final out = malloc<VDBChunk>();
    try {
      final ok = bindings.getChunk(_db, chunkId, out);
      if (ok == 0) return null;
      final c = out.ref;
      final chunk = DocumentChunk(
        chunkId: c.chunkId,
        text: c.text == nullptr ? '' : c.text.toDartString(),
        subject: subjectName(c.subject),
        grade: c.grade,
        chapter: c.chapter,
        page: c.page,
        language: languageName(c.language),
        bookId: c.bookId,
        tokenCount: c.tokenCount,
      );
      bindings.chunkFree(out);
      return chunk;
    } finally {
      malloc.free(out);
    }
  }

  /// Database statistics.
  VectorDBStats get stats {
    _ensureOpen();
    final out = malloc<VDBStats>();
    try {
      bindings.stats(_db, out);
      final s = out.ref;
      return VectorDBStats(
        chunkCount: s.chunkCount,
        vectorDimension: s.vectorDim,
        distanceMetric: kIntToDistance[s.distanceFn] ?? 'cosine',
        fileSizeBytes: s.fileSizeBytes,
      );
    } finally {
      malloc.free(out);
    }
  }

  /// Closes the database and releases native resources.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    bindings.close(_db);
    _db = nullptr;
  }
}

/// The `.vdb` format version supported by the bundled engine.
int vdbAbiVersion() => bindings.abiVersion();

/// A [VectorDB] paired with a [TextEmbedder] so callers can search by raw text:
/// the query is embedded on-device, then hybrid-searched in one call.
///
/// ```dart
/// final edb = await EmbeddedVectorDB.open(
///   dbPath: '.../textbooks.vdb',
///   modelPath: '.../model_quantized.onnx',
///   vocabPath: '.../vocab.txt',
/// );
/// final hits = await edb.search('how to solve a quadratic equation');
/// ```
class EmbeddedVectorDB {
  EmbeddedVectorDB._(this.db, this.embedder);

  /// The underlying database (also usable directly for keyword-only search).
  final VectorDB db;

  /// The on-device query embedder.
  final TextEmbedder embedder;

  /// Opens the database and loads the embedding model + vocab.
  static Future<EmbeddedVectorDB> open({
    required String dbPath,
    required String modelPath,
    required String vocabPath,
    VectorDBConfig? config,
    int dimension = 384,
    Pooling pooling = Pooling.cls,
    String queryInstruction = TextEmbedder.bgeQueryInstruction,
    int maxSeqLen = 256,
  }) async {
    final db = await VectorDB.open(dbPath, config: config);
    final embedder = await TextEmbedder.create(
      modelPath: modelPath,
      vocabPath: vocabPath,
      dimension: dimension,
      pooling: pooling,
      queryInstruction: queryInstruction,
      maxSeqLen: maxSeqLen,
    );
    return EmbeddedVectorDB._(db, embedder);
  }

  /// Embeds [text] on-device, then runs a search. In hybrid/vector modes the
  /// embedding is used as the query vector; [text] is also passed for BM25.
  Future<List<SearchResult>> search(
    String text, {
    int topK = 10,
    SearchMode mode = SearchMode.hybrid,
    double alpha = 0.7,
    MetadataFilter? filter,
  }) async {
    Float32List? vec;
    if (mode != SearchMode.keywordOnly) {
      vec = await embedder.embed(text, isQuery: true);
    }
    return db.search(
      vec,
      queryText: text,
      topK: topK,
      mode: mode,
      alpha: alpha,
      filter: filter,
    );
  }

  /// Closes the database and releases the embedding session.
  Future<void> close() async {
    await embedder.dispose();
    await db.close();
  }
}
