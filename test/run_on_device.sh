#!/usr/bin/env bash
# Cross-compiles the C++ unit tests for arm64-v8a, pushes to the connected
# device, and runs them via adb (PRD §10.2).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
NDK="${ANDROID_NDK_HOME:-/Users/apple/Library/Android/sdk/ndk/29.0.13599879}"
SDK_CMAKE_DIR="/Users/apple/Library/Android/sdk/cmake/3.22.1/bin"
CMAKE="$SDK_CMAKE_DIR/cmake"
NINJA="$SDK_CMAKE_DIR/ninja"
BUILD="$HERE/build-android"
DEVICE_DIR="/data/local/tmp"

DEV="$(adb devices | awk 'NR==2{print $1}')"
if [[ -z "$DEV" ]]; then
  echo "No adb device connected." >&2
  exit 1
fi
echo "Device: $DEV"

"$CMAKE" -S "$HERE" -B "$BUILD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release

"$CMAKE" --build "$BUILD" -j

adb -s "$DEV" push "$BUILD/vectordb_tests" "$DEVICE_DIR/vectordb_tests" >/dev/null
adb -s "$DEV" shell chmod +x "$DEVICE_DIR/vectordb_tests"
echo "=== Running vectordb_tests on device ==="
adb -s "$DEV" shell "cd $DEVICE_DIR && ./vectordb_tests ${*:-}"
