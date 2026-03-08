#ifndef AIC_RUNTIME_BINARYFORMAT_H
#define AIC_RUNTIME_BINARYFORMAT_H

#include <cstdint>

namespace aic::rt {

constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxRank = 4;
constexpr uint32_t kMagic = 0x42434941; // 'AICB' little-endian

enum class Opcode : uint32_t {
  Matmul = 1,
  Relu = 2,
};

struct FileHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t numValues;
  uint32_t numInputs;
  uint32_t numOutputs;
  uint32_t numOps;
};

struct ValueDesc {
  uint32_t id;
  uint32_t rank;
  uint32_t dims[kMaxRank];
};

struct OpRecord {
  uint32_t opcode;
  uint32_t params[7];
};

} // namespace aic::rt

#endif
