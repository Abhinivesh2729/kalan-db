import 'dart:ffi';
import 'dart:io';

/// Name of the native engine library (produced by the CMake `vectordb` target).
const String _libName = 'vectordb';

/// Opens `libvectordb.so` (Android) and exposes it as a [DynamicLibrary].
///
/// The plugin bundles the `.so` into the APK via `ffiPlugin: true`, so on
/// Android it is resolvable by its bare `lib<name>.so` name.
DynamicLibrary openVectorDbLibrary() {
  if (Platform.isAndroid || Platform.isLinux) {
    return DynamicLibrary.open('lib$_libName.so');
  }
  if (Platform.isMacOS || Platform.isIOS) {
    return DynamicLibrary.open('$_libName.framework/$_libName');
  }
  if (Platform.isWindows) {
    return DynamicLibrary.open('$_libName.dll');
  }
  throw UnsupportedError('Unsupported platform: ${Platform.operatingSystem}');
}

/// Lazily-loaded handle to the native engine, shared across the package.
final DynamicLibrary nativeLib = openVectorDbLibrary();
