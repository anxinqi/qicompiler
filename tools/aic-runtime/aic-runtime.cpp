#include "AIC/Runtime/NativeFormat.h"
#include "AIC/Runtime/BinaryFormat.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct InterpModel {
  aic::rt::FileHeader header{};
  std::vector<aic::rt::ValueDesc> values;
  std::vector<uint32_t> inputs;
  std::vector<uint32_t> outputs;
  std::vector<aic::rt::OpRecord> ops;
};

struct NativeModel {
  aic::rt::NativeHeader header{};
  std::vector<aic::rt::NativeTensorDesc> inputs;
  std::vector<aic::rt::NativeTensorDesc> outputs;
};

struct RuntimeConfig {
  std::unordered_map<uint32_t, std::string> inputFiles;
  std::string outputFile;
  std::string metaFile;
};

uint64_t numel(const aic::rt::ValueDesc &v) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < v.rank; ++i)
    n *= v.dims[i];
  return n;
}

uint64_t numel(const aic::rt::NativeTensorDesc &v) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < v.rank; ++i)
    n *= v.dims[i];
  return n;
}

bool parseArgs(int argc, char **argv, std::string &modelPath, RuntimeConfig &cfg) {
  if (argc < 2) {
    llvm::errs() << "Usage: aic-runtime <model.{aicb|dylib}> [--meta path] [--input index:path] [--output path]\n";
    return false;
  }

  modelPath = argv[1];
  for (int i = 2; i < argc; ++i) {
    llvm::StringRef arg(argv[i]);
    if (arg == "--input") {
      if (i + 1 >= argc)
        return false;
      llvm::StringRef payload(argv[++i]);
      auto parts = payload.split(':');
      uint32_t index = 0;
      if (parts.first.getAsInteger(10, index))
        return false;
      cfg.inputFiles[index] = parts.second.str();
      continue;
    }
    if (arg == "--output") {
      if (i + 1 >= argc)
        return false;
      cfg.outputFile = argv[++i];
      continue;
    }
    if (arg == "--meta") {
      if (i + 1 >= argc)
        return false;
      cfg.metaFile = argv[++i];
      continue;
    }
    llvm::errs() << "unknown argument: " << arg << "\n";
    return false;
  }
  return true;
}

bool readTensorFile(const std::string &path, uint64_t expectedElements, std::vector<float> &out) {
  auto mb = llvm::MemoryBuffer::getFile(path);
  if (!mb)
    return false;
  llvm::StringRef bytes = mb.get()->getBuffer();
  if (bytes.size() != expectedElements * sizeof(float))
    return false;
  out.resize(static_cast<size_t>(expectedElements));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return true;
}

bool writeTensorFile(const std::string &path, const std::vector<float> &data) {
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_None);
  if (ec)
    return false;
  os.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
  return true;
}

bool loadInterpModel(llvm::StringRef path, InterpModel &model) {
  auto mb = llvm::MemoryBuffer::getFile(path);
  if (!mb)
    return false;
  llvm::StringRef bytes = mb.get()->getBuffer();
  const char *ptr = bytes.data();
  const char *end = ptr + bytes.size();

  auto readChecked = [&](void *dst, size_t size) {
    if (ptr + size > end)
      return false;
    std::memcpy(dst, ptr, size);
    ptr += size;
    return true;
  };

  if (!readChecked(&model.header, sizeof(model.header)))
    return false;
  if (model.header.magic != aic::rt::kMagic)
    return false;

  model.values.resize(model.header.numValues);
  model.inputs.resize(model.header.numInputs);
  model.outputs.resize(model.header.numOutputs);
  model.ops.resize(model.header.numOps);

  return readChecked(model.values.data(), model.values.size() * sizeof(aic::rt::ValueDesc)) &&
         readChecked(model.inputs.data(), model.inputs.size() * sizeof(uint32_t)) &&
         readChecked(model.outputs.data(), model.outputs.size() * sizeof(uint32_t)) &&
         readChecked(model.ops.data(), model.ops.size() * sizeof(aic::rt::OpRecord));
}

bool executeInterp(const InterpModel &model, const RuntimeConfig &cfg) {
  std::vector<std::vector<float>> tensors(model.values.size());
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (uint32_t inputIndex = 0; inputIndex < model.inputs.size(); ++inputIndex) {
    uint32_t valueId = model.inputs[inputIndex];
    uint64_t n = numel(model.values[valueId]);
    auto it = cfg.inputFiles.find(inputIndex);
    if (it != cfg.inputFiles.end()) {
      if (!readTensorFile(it->second, n, tensors[valueId]))
        return false;
    } else {
      tensors[valueId].resize(static_cast<size_t>(n));
      for (float &v : tensors[valueId])
        v = dist(rng);
    }
  }

  for (const auto &op : model.ops) {
    switch (static_cast<aic::rt::Opcode>(op.opcode)) {
    case aic::rt::Opcode::Matmul: {
      uint32_t lhsId = op.params[0], rhsId = op.params[1], outId = op.params[2];
      uint32_t m = op.params[3], k = op.params[4], n = op.params[5];
      auto &lhs = tensors[lhsId], &rhs = tensors[rhsId], &out = tensors[outId];
      out.assign(static_cast<size_t>(m * n), 0.0f);
      for (uint32_t i = 0; i < m; ++i)
        for (uint32_t j = 0; j < n; ++j)
          for (uint32_t kk = 0; kk < k; ++kk)
            out[i * n + j] += lhs[i * k + kk] * rhs[kk * n + j];
      break;
    }
    case aic::rt::Opcode::Relu: {
      uint32_t inId = op.params[0], outId = op.params[1], n = op.params[2];
      auto &in = tensors[inId], &out = tensors[outId];
      out.resize(static_cast<size_t>(n));
      for (uint32_t i = 0; i < n; ++i)
        out[i] = std::max(0.0f, in[i]);
      break;
    }
    }
  }

  auto &output = tensors[model.outputs.front()];
  llvm::outs() << "run(interp) success: output elements = " << output.size() << "\n";
  if (!cfg.outputFile.empty() && !writeTensorFile(cfg.outputFile, output))
    return false;
  return true;
}

bool loadNativeMeta(llvm::StringRef path, NativeModel &model) {
  auto mb = llvm::MemoryBuffer::getFile(path);
  if (!mb)
    return false;
  llvm::StringRef bytes = mb.get()->getBuffer();
  const char *ptr = bytes.data();
  const char *end = ptr + bytes.size();

  auto readChecked = [&](void *dst, size_t size) {
    if (ptr + size > end)
      return false;
    std::memcpy(dst, ptr, size);
    ptr += size;
    return true;
  };

  if (!readChecked(&model.header, sizeof(model.header)))
    return false;
  if (model.header.magic != aic::rt::kNativeMagic)
    return false;

  model.inputs.resize(model.header.numInputs);
  model.outputs.resize(model.header.numOutputs);
  return readChecked(model.inputs.data(), model.inputs.size() * sizeof(aic::rt::NativeTensorDesc)) &&
         readChecked(model.outputs.data(), model.outputs.size() * sizeof(aic::rt::NativeTensorDesc));
}

using AICEntryFn = int (*)(const float *const *, float *const *);

bool executeNative(const std::string &libPath, const RuntimeConfig &cfg) {
  std::string metaPath = cfg.metaFile.empty() ? (libPath + ".meta") : cfg.metaFile;
  NativeModel meta;
  if (!loadNativeMeta(metaPath, meta)) {
    llvm::errs() << "failed to load native metadata: " << metaPath << "\n";
    return false;
  }

  std::vector<std::vector<float>> inputs(meta.inputs.size());
  std::vector<std::vector<float>> outputs(meta.outputs.size());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (uint32_t i = 0; i < meta.inputs.size(); ++i) {
    uint64_t n = numel(meta.inputs[i]);
    auto it = cfg.inputFiles.find(i);
    if (it != cfg.inputFiles.end()) {
      if (!readTensorFile(it->second, n, inputs[i]))
        return false;
    } else {
      inputs[i].resize(static_cast<size_t>(n));
      for (float &v : inputs[i])
        v = dist(rng);
    }
  }
  for (uint32_t i = 0; i < meta.outputs.size(); ++i)
    outputs[i].resize(static_cast<size_t>(numel(meta.outputs[i])));

  void *h = dlopen(libPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    llvm::errs() << "dlopen failed: " << dlerror() << "\n";
    return false;
  }

  auto fn = reinterpret_cast<AICEntryFn>(dlsym(h, "aic_entry"));
  if (!fn) {
    llvm::errs() << "dlsym(aic_entry) failed\n";
    dlclose(h);
    return false;
  }

  std::vector<const float *> inPtrs(inputs.size());
  std::vector<float *> outPtrs(outputs.size());
  for (size_t i = 0; i < inputs.size(); ++i)
    inPtrs[i] = inputs[i].data();
  for (size_t i = 0; i < outputs.size(); ++i)
    outPtrs[i] = outputs[i].data();

  int rc = fn(inPtrs.data(), outPtrs.data());
  dlclose(h);
  if (rc != 0)
    return false;

  llvm::outs() << "run(native) success: output elements = " << outputs.front().size() << "\n";
  if (!cfg.outputFile.empty() && !writeTensorFile(cfg.outputFile, outputs.front()))
    return false;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);

  RuntimeConfig cfg;
  std::string modelPath;
  if (!parseArgs(argc, argv, modelPath, cfg))
    return 1;

  if (llvm::StringRef(modelPath).ends_with(".aicb")) {
    InterpModel model;
    if (!loadInterpModel(modelPath, model) || !executeInterp(model, cfg))
      return 1;
    return 0;
  }

  if (!executeNative(modelPath, cfg))
    return 1;
  return 0;
}
