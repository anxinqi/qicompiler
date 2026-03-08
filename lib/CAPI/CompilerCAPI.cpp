#include "AIC/CAPI/Compiler.h"

#include "AIC/Compiler/CodegenPipeline.h"
#include "AIC/Dialect/AIC/AICDialect.h"
#include "AIC/Dialect/AIC/AICOps.h"
#include "AIC/Runtime/NativeFormat.h"
#include "AIC/Runtime/BinaryFormat.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace maic = ::mlir::aic;
namespace mrt = ::aic::rt;

struct aic_compiler {
  std::string lastError;
};

namespace {

struct CompiledModel {
  std::vector<mrt::ValueDesc> values;
  std::vector<uint32_t> inputIds;
  std::vector<uint32_t> outputIds;
  std::vector<mrt::OpRecord> interpOps;
};

struct Toolchain {
  std::string mlirTranslate;
  std::string cxx;
};

struct AutoStrategy {
  aic::compiler::AutoTuneOptions tune;
  uint32_t profileWarmup = 5;
  uint32_t profileIters = 30;
};

struct CompileOptions {
  bool nativeBackend = false;
  bool enableFusion = true;
  bool enableTiling = true;
  std::optional<uint32_t> tileSizeOverride;
  aic::compiler::AutoTunePolicy policy = aic::compiler::AutoTunePolicy::Heuristic;
  uint32_t profileWarmup = 5;
  uint32_t profileIters = 30;
};

constexpr const char *kVersion = "0.1.0";

int fail(aic_compiler *compiler, llvm::StringRef message) {
  if (compiler)
    compiler->lastError = message.str();
  return 1;
}

std::string quote(llvm::StringRef s) { return ("\"" + s + "\"").str(); }

bool runCmd(const std::string &cmd) {
  llvm::outs() << "[cmd] " << cmd << "\n";
  return std::system(cmd.c_str()) == 0;
}

uint64_t getNumElements(const mlir::RankedTensorType &ty) {
  return std::accumulate(ty.getShape().begin(), ty.getShape().end(), uint64_t{1},
                         [](uint64_t acc, int64_t d) { return acc * static_cast<uint64_t>(d); });
}

uint64_t getNumElements(const mrt::ValueDesc &v) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < v.rank; ++i)
    n *= v.dims[i];
  return n;
}

std::vector<uint64_t> computeRowMajorStrides(const mrt::ValueDesc &v) {
  std::vector<uint64_t> strides(v.rank, 1);
  for (int i = static_cast<int>(v.rank) - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * v.dims[i + 1];
  return strides;
}

mlir::LogicalResult requireSupportedTensorType(mlir::Location loc, mlir::Type t,
                                               mlir::RankedTensorType &outTy) {
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(t);
  if (!ranked)
    return mlir::emitError(loc) << "expects ranked tensor type";
  if (!ranked.getElementType().isF32())
    return mlir::emitError(loc) << "only f32 tensors are supported";
  if (!ranked.hasStaticShape())
    return mlir::emitError(loc) << "only static shapes are supported";
  if (ranked.getRank() == 0 || ranked.getRank() > static_cast<int64_t>(mrt::kMaxRank))
    return mlir::emitError(loc) << "rank must be in [1, " << mrt::kMaxRank << "]";
  outTy = ranked;
  return mlir::success();
}

mlir::LogicalResult compileMainFunc(mlir::func::FuncOp func, CompiledModel &model) {
  llvm::DenseMap<mlir::Value, uint32_t> valueToId;

  auto addValue = [&](mlir::Value v) -> mlir::FailureOr<uint32_t> {
    if (auto it = valueToId.find(v); it != valueToId.end())
      return it->second;

    mlir::RankedTensorType ty;
    if (mlir::failed(requireSupportedTensorType(func.getLoc(), v.getType(), ty)))
      return mlir::failure();

    mrt::ValueDesc desc{};
    desc.id = static_cast<uint32_t>(model.values.size());
    desc.rank = static_cast<uint32_t>(ty.getRank());
    for (uint32_t i = 0; i < mrt::kMaxRank; ++i)
      desc.dims[i] = 1;
    for (uint32_t i = 0; i < desc.rank; ++i)
      desc.dims[i] = static_cast<uint32_t>(ty.getDimSize(i));

    model.values.push_back(desc);
    valueToId[v] = desc.id;
    return desc.id;
  };

  for (mlir::BlockArgument arg : func.getArguments()) {
    auto id = addValue(arg);
    if (mlir::failed(id))
      return mlir::failure();
    model.inputIds.push_back(*id);
  }

  for (mlir::Block &block : func.getBlocks()) {
    for (mlir::Operation &op : block.getOperations()) {
      if (auto matmul = mlir::dyn_cast<maic::MatmulOp>(op)) {
        auto lhsId = addValue(matmul.getLhs());
        auto rhsId = addValue(matmul.getRhs());
        auto outId = addValue(matmul.getResult());
        if (mlir::failed(lhsId) || mlir::failed(rhsId) || mlir::failed(outId))
          return mlir::failure();

        auto lhsTy = mlir::cast<mlir::RankedTensorType>(matmul.getLhs().getType());
        auto rhsTy = mlir::cast<mlir::RankedTensorType>(matmul.getRhs().getType());
        if (lhsTy.getRank() != 2 || rhsTy.getRank() != 2)
          return matmul.emitOpError("native backend currently supports rank-2 matmul"),
                 mlir::failure();

        mrt::OpRecord rec{};
        rec.opcode = static_cast<uint32_t>(mrt::Opcode::Matmul);
        rec.params[0] = *lhsId;
        rec.params[1] = *rhsId;
        rec.params[2] = *outId;
        rec.params[3] = static_cast<uint32_t>(lhsTy.getDimSize(0));
        rec.params[4] = static_cast<uint32_t>(lhsTy.getDimSize(1));
        rec.params[5] = static_cast<uint32_t>(rhsTy.getDimSize(1));
        model.interpOps.push_back(rec);
        continue;
      }

      if (auto relu = mlir::dyn_cast<maic::ReluOp>(op)) {
        auto inId = addValue(relu.getInput());
        auto outId = addValue(relu.getResult());
        if (mlir::failed(inId) || mlir::failed(outId))
          return mlir::failure();

        auto ty = mlir::cast<mlir::RankedTensorType>(relu.getResult().getType());
        mrt::OpRecord rec{};
        rec.opcode = static_cast<uint32_t>(mrt::Opcode::Relu);
        rec.params[0] = *inId;
        rec.params[1] = *outId;
        rec.params[2] = static_cast<uint32_t>(getNumElements(ty));
        model.interpOps.push_back(rec);
        continue;
      }

      if (auto ret = mlir::dyn_cast<mlir::func::ReturnOp>(op)) {
        for (mlir::Value operand : ret.getOperands()) {
          auto outId = addValue(operand);
          if (mlir::failed(outId))
            return mlir::failure();
          model.outputIds.push_back(*outId);
        }
        continue;
      }

      return op.emitOpError("unsupported op for compiler"), mlir::failure();
    }
  }

  if (model.outputIds.empty())
    return func.emitError("main function must return at least one tensor"),
           mlir::failure();
  return mlir::success();
}

mlir::LogicalResult writeInterpBinary(const CompiledModel &model,
                                      llvm::StringRef outputPath) {
  std::error_code ec;
  llvm::ToolOutputFile out(outputPath, ec, llvm::sys::fs::OF_None);
  if (ec)
    return mlir::failure();

  mrt::FileHeader header{};
  header.magic = mrt::kMagic;
  header.version = mrt::kVersion;
  header.numValues = static_cast<uint32_t>(model.values.size());
  header.numInputs = static_cast<uint32_t>(model.inputIds.size());
  header.numOutputs = static_cast<uint32_t>(model.outputIds.size());
  header.numOps = static_cast<uint32_t>(model.interpOps.size());

  out.os().write(reinterpret_cast<const char *>(&header), sizeof(header));
  out.os().write(reinterpret_cast<const char *>(model.values.data()),
                 model.values.size() * sizeof(mrt::ValueDesc));
  out.os().write(reinterpret_cast<const char *>(model.inputIds.data()),
                 model.inputIds.size() * sizeof(uint32_t));
  out.os().write(reinterpret_cast<const char *>(model.outputIds.data()),
                 model.outputIds.size() * sizeof(uint32_t));
  out.os().write(reinterpret_cast<const char *>(model.interpOps.data()),
                 model.interpOps.size() * sizeof(mrt::OpRecord));
  out.keep();
  return mlir::success();
}

mlir::LogicalResult writeNativeMetadata(const CompiledModel &model,
                                        llvm::StringRef metaPath) {
  std::error_code ec;
  llvm::ToolOutputFile out(metaPath, ec, llvm::sys::fs::OF_None);
  if (ec)
    return mlir::failure();

  mrt::NativeHeader header{};
  header.magic = mrt::kNativeMagic;
  header.version = mrt::kVersion;
  header.numInputs = static_cast<uint32_t>(model.inputIds.size());
  header.numOutputs = static_cast<uint32_t>(model.outputIds.size());
  out.os().write(reinterpret_cast<const char *>(&header), sizeof(header));

  auto writeDesc = [&](uint32_t valueId) {
    const auto &v = model.values[valueId];
    mrt::NativeTensorDesc d{};
    d.rank = v.rank;
    for (uint32_t i = 0; i < mrt::kMaxRank; ++i)
      d.dims[i] = v.dims[i];
    out.os().write(reinterpret_cast<const char *>(&d), sizeof(d));
  };
  for (uint32_t id : model.inputIds)
    writeDesc(id);
  for (uint32_t id : model.outputIds)
    writeDesc(id);
  out.keep();
  return mlir::success();
}

mlir::LogicalResult writeNativeWrapper(const CompiledModel &model,
                                       llvm::StringRef wrapperPath) {
  std::error_code ec;
  llvm::ToolOutputFile out(wrapperPath, ec, llvm::sys::fs::OF_Text);
  if (ec)
    return mlir::failure();

  out.os() << "#include <cstdint>\n";

  llvm::SmallSet<uint32_t, 8> ranks;
  for (uint32_t id : model.inputIds)
    ranks.insert(model.values[id].rank);
  for (uint32_t id : model.outputIds)
    ranks.insert(model.values[id].rank);

  for (uint32_t rank : ranks) {
    out.os() << "struct MemRefR" << rank
             << " { float *allocated; float *aligned; int64_t offset; int64_t sizes["
             << rank << "]; int64_t strides[" << rank << "]; };\n";
  }

  out.os() << "extern \"C\" void _mlir_ciface_main(";
  bool first = true;
  auto emitArgType = [&](uint32_t rank) {
    if (!first)
      out.os() << ", ";
    out.os() << "MemRefR" << rank << "*";
    first = false;
  };
  for (uint32_t id : model.outputIds)
    emitArgType(model.values[id].rank);
  for (uint32_t id : model.inputIds)
    emitArgType(model.values[id].rank);
  out.os() << ");\n";

  out.os()
      << "extern \"C\" int aic_entry(const float *const *inputs, float *const *outputs) {\n";
  for (size_t i = 0; i < model.inputIds.size(); ++i) {
    const auto &v = model.values[model.inputIds[i]];
    auto strides = computeRowMajorStrides(v);
    out.os() << "  MemRefR" << v.rank << " in" << i << "{};\n";
    out.os() << "  in" << i << ".allocated = const_cast<float *>(inputs[" << i
             << "]);\n";
    out.os() << "  in" << i << ".aligned = const_cast<float *>(inputs[" << i
             << "]);\n";
    out.os() << "  in" << i << ".offset = 0;\n";
    for (uint32_t r = 0; r < v.rank; ++r) {
      out.os() << "  in" << i << ".sizes[" << r << "] = " << v.dims[r] << ";\n";
      out.os() << "  in" << i << ".strides[" << r << "] = " << strides[r] << ";\n";
    }
  }

  for (size_t i = 0; i < model.outputIds.size(); ++i) {
    const auto &v = model.values[model.outputIds[i]];
    out.os() << "  MemRefR" << v.rank << " out" << i << "{};\n";
  }

  out.os() << "  _mlir_ciface_main(";
  first = true;
  for (size_t i = 0; i < model.outputIds.size(); ++i) {
    if (!first)
      out.os() << ", ";
    out.os() << "&out" << i;
    first = false;
  }
  for (size_t i = 0; i < model.inputIds.size(); ++i) {
    if (!first)
      out.os() << ", ";
    out.os() << "&in" << i;
    first = false;
  }
  out.os() << ");\n";

  for (size_t i = 0; i < model.outputIds.size(); ++i) {
    const auto &v = model.values[model.outputIds[i]];
    out.os() << "  const uint64_t n" << i << " = " << getNumElements(v) << ";\n";
    out.os() << "  float *src" << i << " = out" << i << ".aligned + out" << i
             << ".offset;\n";
    out.os() << "  for (uint64_t j = 0; j < n" << i << "; ++j) outputs[" << i
             << "][j] = src" << i << "[j];\n";
  }
  out.os() << "  return 0;\n";
  out.os() << "}\n";
  out.keep();
  return mlir::success();
}

Toolchain detectToolchain() {
  auto envOr = [](const char *key, const char *fallback) {
    const char *v = std::getenv(key);
    return std::string(v ? v : fallback);
  };
  return Toolchain{
      envOr("MLIR_TRANSLATE_BIN", "../llvm-project/llvm-project/build/bin/mlir-translate"),
      envOr("CXX", "clang++"),
  };
}

mlir::LogicalResult compileWithCodegenConfig(
    const CompiledModel &model, llvm::StringRef inputPath, llvm::StringRef outputPath,
    const Toolchain &tc, const aic::compiler::CodegenPipelineConfig &cfg) {
  std::string step1 = (outputPath + ".step1.mlir").str();
  std::string step2 = (outputPath + ".step2.mlir").str();
  std::string llvmIR = (outputPath + ".ll").str();
  std::string wrapper = (outputPath + ".wrapper.cpp").str();

  if (mlir::failed(aic::compiler::runCodegenPassPipeline(inputPath, step1, step2, cfg)))
    return mlir::failure();

  std::string cmd3 =
      tc.mlirTranslate + " --mlir-to-llvmir " + quote(step2) + " -o " + quote(llvmIR);
  if (!runCmd(cmd3))
    return mlir::failure();

  if (mlir::failed(writeNativeWrapper(model, wrapper)))
    return mlir::failure();

  std::string cmd4 = tc.cxx + " -O3 -Wno-override-module -shared -fPIC " + quote(llvmIR) + " " +
                     quote(wrapper) + " -o " + quote(outputPath);
  if (!runCmd(cmd4))
    return mlir::failure();

  return writeNativeMetadata(model, outputPath.str() + ".meta");
}

using AICEntryFn = int (*)(const float *const *, float *const *);

std::optional<double> benchmarkEntryLatency(const CompiledModel &model,
                                            llvm::StringRef dylibPath,
                                            const AutoStrategy &strategy) {
  void *lib = dlopen(dylibPath.str().c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    llvm::errs() << "dlopen failed for " << dylibPath << ": " << dlerror() << "\n";
    return std::nullopt;
  }
  auto sym = dlsym(lib, "aic_entry");
  if (!sym) {
    llvm::errs() << "dlsym(aic_entry) failed for " << dylibPath << "\n";
    dlclose(lib);
    return std::nullopt;
  }
  auto fn = reinterpret_cast<AICEntryFn>(sym);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::vector<float>> inputBufs(model.inputIds.size());
  std::vector<const float *> inputPtrs(model.inputIds.size(), nullptr);
  for (size_t i = 0; i < model.inputIds.size(); ++i) {
    uint64_t n = getNumElements(model.values[model.inputIds[i]]);
    inputBufs[i].resize(n);
    for (uint64_t j = 0; j < n; ++j)
      inputBufs[i][j] = dist(rng);
    inputPtrs[i] = inputBufs[i].data();
  }

  std::vector<std::vector<float>> outputBufs(model.outputIds.size());
  std::vector<float *> outputPtrs(model.outputIds.size(), nullptr);
  for (size_t i = 0; i < model.outputIds.size(); ++i) {
    uint64_t n = getNumElements(model.values[model.outputIds[i]]);
    outputBufs[i].resize(n, 0.0f);
    outputPtrs[i] = outputBufs[i].data();
  }

  for (uint32_t i = 0; i < strategy.profileWarmup; ++i) {
    if (fn(inputPtrs.data(), outputPtrs.data()) != 0) {
      dlclose(lib);
      return std::nullopt;
    }
  }

  auto t0 = std::chrono::high_resolution_clock::now();
  for (uint32_t i = 0; i < strategy.profileIters; ++i) {
    if (fn(inputPtrs.data(), outputPtrs.data()) != 0) {
      dlclose(lib);
      return std::nullopt;
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  dlclose(lib);

  double totalUs =
      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(t1 - t0)
          .count();
  return totalUs / static_cast<double>(strategy.profileIters);
}

void cleanupCodegenIntermediates(llvm::StringRef basePath) {
  const char *suffixes[] = {".step1.mlir", ".step2.mlir", ".ll", ".wrapper.cpp"};
  for (const char *suffix : suffixes)
    llvm::sys::fs::remove((basePath + suffix).str(), true);
}

mlir::LogicalResult compileNativeMLIR(const CompiledModel &model,
                                      llvm::StringRef inputPath,
                                      llvm::StringRef outputPath,
                                      const Toolchain &tc,
                                      const AutoStrategy &strategy) {
  std::vector<aic::compiler::CodegenPipelineConfig> candidates =
      aic::compiler::buildCodegenConfigs(inputPath, strategy.tune);
  if (candidates.empty())
    return mlir::failure();

  if (strategy.tune.policy == aic::compiler::AutoTunePolicy::Heuristic)
    return compileWithCodegenConfig(model, inputPath, outputPath, tc, candidates.front());

  double bestLatencyUs = std::numeric_limits<double>::infinity();
  std::optional<aic::compiler::CodegenPipelineConfig> bestCfg;
  std::string bestArtifact;

  for (size_t i = 0; i < candidates.size(); ++i) {
    std::string candOut = (outputPath + ".cand." + std::to_string(i) + ".dylib").str();
    if (mlir::failed(compileWithCodegenConfig(model, inputPath, candOut, tc, candidates[i]))) {
      cleanupCodegenIntermediates(candOut);
      continue;
    }
    auto latencyUs = benchmarkEntryLatency(model, candOut, strategy);
    if (!latencyUs.has_value()) {
      cleanupCodegenIntermediates(candOut);
      llvm::sys::fs::remove(candOut, true);
      llvm::sys::fs::remove(candOut + ".meta", true);
      continue;
    }

    llvm::outs() << "[profile] candidate #" << i
                 << " fusion=" << (candidates[i].enableFusion ? "on" : "off")
                 << " tiling=" << (candidates[i].enableTiling ? "on" : "off");
    if (candidates[i].enableTiling)
      llvm::outs() << " tile=" << candidates[i].tileSize;
    llvm::outs() << " latency(us)=" << *latencyUs << "\n";

    if (*latencyUs < bestLatencyUs) {
      if (!bestArtifact.empty()) {
        llvm::sys::fs::remove(bestArtifact, true);
        llvm::sys::fs::remove(bestArtifact + ".meta", true);
      }
      bestLatencyUs = *latencyUs;
      bestCfg = candidates[i];
      bestArtifact = std::move(candOut);
    } else {
      llvm::sys::fs::remove(candOut, true);
      llvm::sys::fs::remove(candOut + ".meta", true);
    }
    cleanupCodegenIntermediates(candOut);
  }

  if (!bestCfg.has_value())
    return mlir::failure();

  llvm::sys::fs::remove(outputPath.str(), true);
  llvm::sys::fs::remove(outputPath.str() + ".meta", true);

  std::error_code ec = llvm::sys::fs::rename(bestArtifact, outputPath.str());
  if (ec)
    return mlir::failure();
  ec = llvm::sys::fs::rename(bestArtifact + ".meta", outputPath.str() + ".meta");
  if (ec)
    return mlir::failure();

  llvm::outs() << "[profile] selected fusion=" << (bestCfg->enableFusion ? "on" : "off")
               << " tiling=" << (bestCfg->enableTiling ? "on" : "off");
  if (bestCfg->enableTiling)
    llvm::outs() << " tile=" << bestCfg->tileSize;
  llvm::outs() << " avg_latency(us)=" << bestLatencyUs << "\n";
  return mlir::success();
}

std::optional<CompileOptions> normalizeOptions(const aic_compile_options_t *options,
                                               std::string &error) {
  CompileOptions out;
  if (!options)
    return out;

  if (options->backend == AIC_BACKEND_INTERP)
    out.nativeBackend = false;
  else if (options->backend == AIC_BACKEND_NATIVE)
    out.nativeBackend = true;
  else {
    error = "invalid backend value";
    return std::nullopt;
  }

  if (options->auto_policy == AIC_AUTO_POLICY_HEURISTIC)
    out.policy = aic::compiler::AutoTunePolicy::Heuristic;
  else if (options->auto_policy == AIC_AUTO_POLICY_PROFILE)
    out.policy = aic::compiler::AutoTunePolicy::Profile;
  else {
    error = "invalid auto_policy value";
    return std::nullopt;
  }

  out.enableFusion = options->enable_fusion != 0;
  out.enableTiling = options->enable_tiling != 0;
  if (options->tile_size > 0)
    out.tileSizeOverride = options->tile_size;
  out.profileWarmup = options->profile_warmup;
  if (options->profile_iters == 0) {
    error = "profile_iters must be > 0";
    return std::nullopt;
  }
  out.profileIters = options->profile_iters;
  return out;
}

int compileImpl(aic_compiler *compiler, llvm::StringRef inputPath,
                llvm::StringRef outputPath, const CompileOptions &opts) {
  mlir::DialectRegistry registry;
  registry.insert<maic::AICDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = mlir::parseSourceFile<mlir::ModuleOp>(inputPath, &context);
  if (!module)
    return fail(compiler, "failed to parse input mlir");

  auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
  if (!func)
    return fail(compiler, "missing @main function");

  CompiledModel model;
  if (mlir::failed(compileMainFunc(func, model)))
    return fail(compiler, "failed to compile @main");

  mlir::LogicalResult rc = mlir::failure();
  if (!opts.nativeBackend) {
    rc = writeInterpBinary(model, outputPath);
  } else {
    AutoStrategy strategy;
    strategy.tune.policy = opts.policy;
    strategy.tune.enableFusion = opts.enableFusion;
    strategy.tune.enableTiling = opts.enableTiling;
    strategy.tune.tileSizeOverride = opts.tileSizeOverride;
    strategy.profileWarmup = opts.profileWarmup;
    strategy.profileIters = opts.profileIters;
    rc = compileNativeMLIR(model, inputPath, outputPath, detectToolchain(), strategy);
  }

  if (mlir::failed(rc))
    return fail(compiler, "compile failed");
  compiler->lastError.clear();
  return 0;
}

} // namespace

extern "C" {

aic_compiler_t *aic_compiler_create(void) { return new aic_compiler_t(); }

void aic_compiler_destroy(aic_compiler_t *compiler) { delete compiler; }

int aic_compile_from_file(aic_compiler_t *compiler, const char *input_mlir_path,
                          const char *output_path,
                          const aic_compile_options_t *options) {
  if (!compiler)
    return 1;
  if (!input_mlir_path || !output_path)
    return fail(compiler, "null input/output path");
  std::string error;
  auto normalized = normalizeOptions(options, error);
  if (!normalized)
    return fail(compiler, error);
  return compileImpl(compiler, input_mlir_path, output_path, *normalized);
}

int aic_compile_from_buffer(aic_compiler_t *compiler, const char *mlir_text,
                            const char *output_path,
                            const aic_compile_options_t *options) {
  if (!compiler)
    return 1;
  if (!mlir_text || !output_path)
    return fail(compiler, "null mlir buffer or output path");
  std::string error;
  auto normalized = normalizeOptions(options, error);
  if (!normalized)
    return fail(compiler, error);

  int fd = -1;
  llvm::SmallString<128> tempInputPath;
  if (std::error_code ec =
          llvm::sys::fs::createTemporaryFile("aic-buffer-input", "mlir", fd,
                                             tempInputPath))
    return fail(compiler, ("failed to create temp file: " + ec.message()).c_str());

  {
    llvm::raw_fd_ostream os(fd, true);
    os << mlir_text;
    os.flush();
    if (os.has_error()) {
      llvm::sys::fs::remove(tempInputPath, true);
      return fail(compiler, "failed to write temp mlir file");
    }
  }

  int rc = compileImpl(compiler, tempInputPath.str().str(), output_path, *normalized);
  llvm::sys::fs::remove(tempInputPath, true);
  return rc;
}

const char *aic_compiler_last_error(const aic_compiler_t *compiler) {
  if (!compiler)
    return "null compiler";
  return compiler->lastError.c_str();
}

const char *aic_compiler_get_version(void) { return kVersion; }

} // extern "C"
