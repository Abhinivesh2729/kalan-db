# Keep ONNX Runtime (loaded reflectively / via JNI). Stripping these breaks
# on-device embedding inference used by the RAG pipeline.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Flutter embedding + plugin registrant (referenced from generated/native code).
-keep class io.flutter.** { *; }
-keep class io.flutter.plugins.** { *; }
-dontwarn io.flutter.**
