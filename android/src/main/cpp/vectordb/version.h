#ifndef VECTORDB_VERSION_H
#define VECTORDB_VERSION_H

// .vdb binary format version (PRD §4.2 header `version` field).
#define VDB_FORMAT_VERSION 1u

// Native engine ABI version. Bumped when the FFI contract changes so the Dart
// side can detect a mismatch between the bundled .so and the bindings.
#define VDB_ABI_VERSION 1

#endif  // VECTORDB_VERSION_H
