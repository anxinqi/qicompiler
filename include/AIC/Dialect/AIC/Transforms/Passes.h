#ifndef AIC_DIALECT_AIC_TRANSFORMS_PASSES_H
#define AIC_DIALECT_AIC_TRANSFORMS_PASSES_H

#include "mlir/Pass/PassOptions.h"

#include <memory>

namespace mlir {
class Pass;
class OpPassManager;
template <typename DerivedT> class PassPipelineOptions;

namespace aic {
std::unique_ptr<Pass> createLowerAICToLinalgPass();

#define GEN_PASS_DECL
#include "AIC/Dialect/AIC/Transforms/Passes.h.inc"

struct AICAutoTunePipelineOptions
    : public mlir::PassPipelineOptions<AICAutoTunePipelineOptions> {
  Option<bool> enableFusion{
      *this, "enable-fusion",
      llvm::cl::desc("Whether fusion candidates are enabled"),
      llvm::cl::init(true)};
  Option<bool> enableTiling{
      *this, "enable-tiling",
      llvm::cl::desc("Whether tiling candidates are enabled"),
      llvm::cl::init(true)};
  Option<unsigned> tileSize{
      *this, "tile-size",
      llvm::cl::desc("Force tile size when non-zero"), llvm::cl::init(0)};
  Option<std::string> policy{
      *this, "policy",
      llvm::cl::desc("Auto tune policy: heuristic or profile"),
      llvm::cl::init("heuristic")};
};

void buildAICAutoTunePipeline(mlir::OpPassManager &pm,
                              const AICAutoTunePipelineOptions &opts);
void registerAICAutoTunePasses();
void registerAICAutoTunePipelines();
void registerAICPasses();
} // namespace aic
} // namespace mlir

#endif
