/// Low-level dart:ffi bindings to libvectordb.so (PRD §7).
// Function typedefs are intentionally private; they are only used internally.
// ignore_for_file: library_private_types_in_public_api
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'native_loader.dart';

// ---- Native structs (layout must match ffi_bridge.h exactly) ----------------

final class VDBConfig extends Struct {
  @Int32()
  external int efSearch;
  @Int32()
  external int verifyChecksum;
}

final class VDBFilter extends Struct {
  @Int32()
  external int subject;
  @Int32()
  external int grade;
  @Int32()
  external int chapter;
  @Int32()
  external int language;
  external Pointer<Uint8> bookIds;
  @Int32()
  external int bookIdsCount;
}

final class VDBResult extends Struct {
  @Uint32()
  external int chunkId;
  @Float()
  external double score;
  @Float()
  external double vectorScore;
  @Float()
  external double bm25Score;
  external Pointer<Utf8> text;
  @Uint8()
  external int subject;
  @Uint8()
  external int grade;
  @Uint16()
  external int chapter;
  @Uint16()
  external int page;
  @Uint8()
  external int language;
  @Uint8()
  external int bookId;
}

final class VDBStats extends Struct {
  @Uint32()
  external int chunkCount;
  @Uint32()
  external int vectorDim;
  @Uint8()
  external int distanceFn;
  @Uint64()
  external int fileSizeBytes;
}

final class VDBChunk extends Struct {
  external Pointer<Utf8> text;
  @Uint32()
  external int chunkId;
  @Uint8()
  external int subject;
  @Uint8()
  external int grade;
  @Uint8()
  external int language;
  @Uint8()
  external int bookId;
  @Uint16()
  external int chapter;
  @Uint16()
  external int page;
  @Uint16()
  external int tokenCount;
}

// ---- Function signatures ----------------------------------------------------

typedef _OpenNative = Pointer<Void> Function(Pointer<Utf8>, Pointer<VDBConfig>);
typedef _OpenDart = Pointer<Void> Function(Pointer<Utf8>, Pointer<VDBConfig>);

typedef _IsOpenNative = Int32 Function(Pointer<Void>);
typedef _IsOpenDart = int Function(Pointer<Void>);

typedef _CloseNative = Void Function(Pointer<Void>);
typedef _CloseDart = void Function(Pointer<Void>);

typedef _LastErrorNative = Pointer<Utf8> Function(Pointer<Void>);
typedef _LastErrorDart = Pointer<Utf8> Function(Pointer<Void>);

typedef _SearchNative =
    Pointer<Void> Function(
      Pointer<Void>,
      Pointer<Float>,
      Int32,
      Pointer<Utf8>,
      Int32,
      Int32,
      Float,
      Pointer<VDBFilter>,
    );
typedef _SearchDart =
    Pointer<Void> Function(
      Pointer<Void>,
      Pointer<Float>,
      int,
      Pointer<Utf8>,
      int,
      int,
      double,
      Pointer<VDBFilter>,
    );

typedef _ResultsCountNative = Int32 Function(Pointer<Void>);
typedef _ResultsCountDart = int Function(Pointer<Void>);

typedef _ResultsGetNative = Pointer<VDBResult> Function(Pointer<Void>, Int32);
typedef _ResultsGetDart = Pointer<VDBResult> Function(Pointer<Void>, int);

typedef _ResultsFreeNative = Void Function(Pointer<Void>);
typedef _ResultsFreeDart = void Function(Pointer<Void>);

typedef _GetChunkNative =
    Int32 Function(Pointer<Void>, Uint32, Pointer<VDBChunk>);
typedef _GetChunkDart = int Function(Pointer<Void>, int, Pointer<VDBChunk>);

typedef _ChunkFreeNative = Void Function(Pointer<VDBChunk>);
typedef _ChunkFreeDart = void Function(Pointer<VDBChunk>);

typedef _StatsNative = Void Function(Pointer<Void>, Pointer<VDBStats>);
typedef _StatsDart = void Function(Pointer<Void>, Pointer<VDBStats>);

typedef _AbiNative = Int32 Function();
typedef _AbiDart = int Function();

/// Resolved native function handles.
class VdbBindings {
  VdbBindings(DynamicLibrary lib)
    : open = lib.lookupFunction<_OpenNative, _OpenDart>('vdb_open'),
      isOpen = lib.lookupFunction<_IsOpenNative, _IsOpenDart>('vdb_is_open'),
      close = lib.lookupFunction<_CloseNative, _CloseDart>('vdb_close'),
      lastError = lib.lookupFunction<_LastErrorNative, _LastErrorDart>(
        'vdb_last_error',
      ),
      search = lib.lookupFunction<_SearchNative, _SearchDart>('vdb_search'),
      resultsCount = lib.lookupFunction<_ResultsCountNative, _ResultsCountDart>(
        'vdb_results_count',
      ),
      resultsGet = lib.lookupFunction<_ResultsGetNative, _ResultsGetDart>(
        'vdb_results_get',
      ),
      resultsFree = lib.lookupFunction<_ResultsFreeNative, _ResultsFreeDart>(
        'vdb_results_free',
      ),
      getChunk = lib.lookupFunction<_GetChunkNative, _GetChunkDart>(
        'vdb_get_chunk',
      ),
      chunkFree = lib.lookupFunction<_ChunkFreeNative, _ChunkFreeDart>(
        'vdb_chunk_free',
      ),
      stats = lib.lookupFunction<_StatsNative, _StatsDart>('vdb_stats'),
      abiVersion = lib.lookupFunction<_AbiNative, _AbiDart>('vdb_abi_version');

  final _OpenDart open;
  final _IsOpenDart isOpen;
  final _CloseDart close;
  final _LastErrorDart lastError;
  final _SearchDart search;
  final _ResultsCountDart resultsCount;
  final _ResultsGetDart resultsGet;
  final _ResultsFreeDart resultsFree;
  final _GetChunkDart getChunk;
  final _ChunkFreeDart chunkFree;
  final _StatsDart stats;
  final _AbiDart abiVersion;
}

/// Process-wide bindings instance.
final VdbBindings bindings = VdbBindings(nativeLib);
