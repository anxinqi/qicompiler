#include "AIC/Compiler/CodegenPipeline.h"

#include "AIC/Dialect/AIC/AICDialect.h"
#include "AIC/Dialect/AIC/Transforms/Passes.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"

#include <algorithm>
#include <vector>

namespace maic = ::mlir::aic;

namespace aic::compiler {

namespace {

void registerCodegenPipelinePasses() {
  static bool initialized = false;
  if (initialized)
    return;
  maic::registerAICPasses();
  mlir::affine::registerAffinePasses();
  initialized = true;
}

} // namespace

mlir::LogicalResult runCodegenPassPipeline(llvm::StringRef inputPath, llvm::StringRef step1Path,
                                           llvm::StringRef step2Path,
                                           const CodegenPipelineConfig &cfg) {
  registerCodegenPipelinePasses();

  mlir::DialectRegistry registry;
  registry.insert<maic::AICDialect, mlir::func::FuncDialect>();
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::cf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);

  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = mlir::parseSourceFile<mlir::ModuleOp>(inputPath, &context);
  if (!module)
    return mlir::failure();

  mlir::PassManager pm1(&context);
  pm1.addNestedPass<mlir::func::FuncOp>(maic::createLowerAICToLinalgPass());
  if (mlir::failed(pm1.run(*module)))
    return mlir::failure();

  {
    std::error_code ec;
    llvm::ToolOutputFile out(step1Path, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return mlir::failure();
    module->print(out.os());
    out.keep();
  }

  mlir::PassManager pm2(&context);
  if (cfg.enableFusion)
    pm2.addPass(mlir::createLinalgElementwiseOpFusionPass());

  mlir::bufferization::OneShotBufferizePassOptions oneShotOpts;
  oneShotOpts.bufferizeFunctionBoundaries = true;
  pm2.addPass(mlir::bufferization::createOneShotBufferizePass(oneShotOpts));
  pm2.addNestedPass<mlir::func::FuncOp>(mlir::LLVM::createLLVMRequestCWrappersPass());
  pm2.addPass(mlir::createConvertLinalgToAffineLoopsPass());

  if (cfg.enableTiling) {
    auto &funcPm = pm2.nest<mlir::func::FuncOp>();
    std::string tilePipeline = "affine-loop-tile{tile-size=" + std::to_string(cfg.tileSize) + "}";
    if (mlir::failed(mlir::parsePassPipeline(tilePipeline, funcPm)))
      return mlir::failure();
  }

  pm2.addPass(mlir::createLowerAffinePass());
  pm2.addPass(mlir::createSCFToControlFlowPass());
  pm2.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm2.addPass(mlir::createArithToLLVMConversionPass());
  pm2.addPass(mlir::createConvertFuncToLLVMPass());
  pm2.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm2.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm2.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm2.run(*module)))
    return mlir::failure();

  {
    std::error_code ec;
    llvm::ToolOutputFile out(step2Path, ec, llvm::sys::fs::OF_Text);
    if (ec)
      return mlir::failure();
    module->print(out.os());
    out.keep();
  }
  return mlir::success();
}

std::vector<CodegenPipelineConfig> buildCodegenConfigs(llvm::StringRef inputPath,
                                                       const AutoTuneOptions &opts) {
  registerCodegenPipelinePasses();

  mlir::DialectRegistry registry;
  registry.insert<maic::AICDialect, mlir::func::FuncDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  auto module = mlir::parseSourceFile<mlir::ModuleOp>(inputPath, &context);
  if (!module)
    return {};

  maic::AICAutoTunePipelineOptions autoTuneOpts;
  autoTuneOpts.enableFusion = opts.enableFusion;
  autoTuneOpts.enableTiling = opts.enableTiling;
  autoTuneOpts.tileSize = opts.tileSizeOverride.has_value() ? *opts.tileSizeOverride : 0;
  autoTuneOpts.policy =
      opts.policy == AutoTunePolicy::Profile ? "profile" : "heuristic";

  mlir::PassManager pm(&context);
  maic::buildAICAutoTunePipeline(pm, autoTuneOpts);
  if (mlir::failed(pm.run(*module)))
    return {};

  mlir::func::FuncOp mainFunc = module->lookupSymbol<mlir::func::FuncOp>("main");
  if (!mainFunc)
    return {};

  auto policyAttr =
      mlir::dyn_cast_or_null<mlir::StringAttr>(mainFunc->getAttr("aic.autotune.policy"));
  bool profile = policyAttr && policyAttr.getValue() == "profile";
  bool enableFusion =
      mlir::cast<mlir::BoolAttr>(mainFunc->getAttr("aic.autotune.enable_fusion")).getValue();
  bool enableTiling =
      mlir::cast<mlir::BoolAttr>(mainFunc->getAttr("aic.autotune.enable_tiling")).getValue();
  auto tileArray =
      mlir::cast<mlir::DenseI64ArrayAttr>(mainFunc->getAttr("aic.autotune.tile_candidates"));

  std::vector<uint32_t> tileCandidates;
  for (int64_t v : tileArray.asArrayRef()) {
    if (v > 0)
      tileCandidates.push_back(static_cast<uint32_t>(v));
  }
  if (tileCandidates.empty())
    tileCandidates.push_back(32);

  if (!profile) {
    CodegenPipelineConfig cfg;
    cfg.enableFusion = enableFusion;
    cfg.enableTiling = enableTiling;
    cfg.tileSize = tileCandidates.front();
    return {cfg};
  }

  std::vector<bool> fusionCandidates = enableFusion ? std::vector<bool>{true, false}
                                                     : std::vector<bool>{false};
  std::vector<CodegenPipelineConfig> configs;
  for (bool fusion : fusionCandidates) {
    CodegenPipelineConfig noTile;
    noTile.enableFusion = fusion;
    noTile.enableTiling = false;
    noTile.tileSize = 1;
    configs.push_back(noTile);
    if (!opts.enableTiling)
      continue;
    for (uint32_t tile : tileCandidates) {
      CodegenPipelineConfig c;
      c.enableFusion = fusion;
      c.enableTiling = true;
      c.tileSize = tile;
      configs.push_back(c);
    }
  }
  return configs;
}

} // namespace aic::compiler
