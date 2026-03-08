#ifndef AIC_COMPILER_CODEGENPIPELINE_H
#define AIC_COMPILER_CODEGENPIPELINE_H

#include "llvm/ADT/StringRef.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace aic::compiler {

enum class AutoTunePolicy { Heuristic, Profile };

struct CodegenPipelineConfig {
  bool enableFusion = true;
  bool enableTiling = true;
  uint32_t tileSize = 32;
};

struct AutoTuneOptions {
  AutoTunePolicy policy = AutoTunePolicy::Heuristic;
  bool enableFusion = true;
  bool enableTiling = true;
  std::optional<uint32_t> tileSizeOverride;
};

// Lowers input MLIR through AIC->Linalg and progressive lowering to LLVM dialect.
// Emits textual IR snapshots at step1Path and step2Path.
mlir::LogicalResult runCodegenPassPipeline(llvm::StringRef inputPath, llvm::StringRef step1Path,
                                           llvm::StringRef step2Path,
                                           const CodegenPipelineConfig &cfg);

// Builds one or more codegen configs from auto-tune options.
std::vector<CodegenPipelineConfig>
buildCodegenConfigs(llvm::StringRef inputPath, const AutoTuneOptions &opts);

} // namespace aic::compiler

#endif // AIC_COMPILER_CODEGENPIPELINE_H
