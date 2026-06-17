// Internal error type. All engine code throws VdbException; the FFI bridge
// (M5) catches it at the boundary and reports via vdb_last_error (PRD §11).
#ifndef VECTORDB_COMMON_ERRORS_H
#define VECTORDB_COMMON_ERRORS_H

#include <stdexcept>
#include <string>

namespace vdb {

enum class ErrorCode {
  kOk = 0,
  kIoError,             // file open / read / mmap failure
  kBadMagic,            // not a .vdb file
  kUnsupportedVersion,  // format version mismatch
  kCorrupt,             // checksum mismatch / malformed section
  kOutOfBounds,         // section offset/length outside the file
  kInvalidArgument,     // bad caller input
  kNotFound,            // chunk id not present
  kInternal,            // unexpected internal failure
};

class VdbException : public std::runtime_error {
 public:
  VdbException(ErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}

  ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

}  // namespace vdb

#endif  // VECTORDB_COMMON_ERRORS_H
