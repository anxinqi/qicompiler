#ifndef AIC_RUNTIME_NATIVEFORMAT_H
#define AIC_RUNTIME_NATIVEFORMAT_H

#include "AIC/Runtime/BinaryFormat.h"

#include <cstdint>

namespace aic::rt {

constexpr uint32_t kNativeMagic = 0x54434941; // 'AICT'

struct NativeHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t numInputs;
  uint32_t numOutputs;
};

struct NativeTensorDesc {
  uint32_t rank;
  uint32_t dims[kMaxRank];
};

// Backward-compat aliases.
constexpr uint32_t kAOTMagic = kNativeMagic;
using AOTHeader = NativeHeader;
using AOTTensorDesc = NativeTensorDesc;

} // namespace aic::rt

#endif
