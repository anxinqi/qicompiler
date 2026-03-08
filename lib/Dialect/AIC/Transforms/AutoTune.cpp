#include "AIC/Dialect/AIC/AICOps.h"
#include "AIC/Dialect/AIC/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include <algorithm>
#include <vector>

namespace mlir::aic {

#define GEN_PASS_DEF_AICAUTOFUSIONPASS
#define GEN_PASS_DEF_AICAUTOTILINGPASS
#include "AIC/Dialect/AIC/Transforms/Passes.h.inc"

namespace {

static uint32_t computeHeuristicTile(func::FuncOp func) {
  uint32_t heuristicTile = 32;
  func.walk([&](MatmulOp op) {
    if (heuristicTile != 32)
      return;
    auto lhsTy = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsTy = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsTy || !rhsTy || lhsTy.getRank() != 2 || rhsTy.getRank() != 2)
      return;
    uint32_t m = static_cast<uint32_t>(lhsTy.getDimSize(0));
    uint32_t k = static_cast<uint32_t>(lhsTy.getDimSize(1));
    uint32_t n = static_cast<uint32_t>(rhsTy.getDimSize(1));
    uint32_t mnkMin = std::min(m, std::min(k, n));
    if (mnkMin <= 16)
      heuristicTile = 8;
    else if (mnkMin <= 64)
      heuristicTile = 16;
    else
      heuristicTile = 32;
  });
  return heuristicTile;
}

struct AICAutoFusionPass
    : public impl::AICAutoFusionPassBase<AICAutoFusionPass> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AICAutoFusionPass)
  using Base::Base;

  void runOnOperation() final {
    func::FuncOp func = getOperation();
    OpBuilder b(func.getContext());
    func->setAttr("aic.autotune.policy", b.getStringAttr(policy));
    func->setAttr("aic.autotune.enable_fusion", b.getBoolAttr(enableFusion));
  }
};

struct AICAutoTilingPass
    : public impl::AICAutoTilingPassBase<AICAutoTilingPass> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AICAutoTilingPass)
  using Base::Base;

  void runOnOperation() final {
    func::FuncOp func = getOperation();
    OpBuilder b(func.getContext());

    const uint32_t heuristicTile = computeHeuristicTile(func);
    std::vector<int64_t> tiles;
    if (tileSize > 0) {
      tiles.push_back(static_cast<int64_t>(tileSize));
    } else if (policy == "profile") {
      tiles = {8, 16, 32, 64, static_cast<int64_t>(heuristicTile)};
      std::sort(tiles.begin(), tiles.end());
      tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
    } else {
      tiles.push_back(static_cast<int64_t>(heuristicTile));
    }

    func->setAttr("aic.autotune.policy", b.getStringAttr(policy));
    func->setAttr("aic.autotune.enable_tiling", b.getBoolAttr(enableTiling));
    func->setAttr("aic.autotune.tile_candidates", b.getDenseI64ArrayAttr(tiles));
  }
};

} // namespace

void buildAICAutoTunePipeline(OpPassManager &pm,
                              const AICAutoTunePipelineOptions &opts) {
  AICAutoFusionPassOptions fusionOpts;
  fusionOpts.enableFusion = opts.enableFusion;
  fusionOpts.policy = opts.policy;

  AICAutoTilingPassOptions tilingOpts;
  tilingOpts.enableTiling = opts.enableTiling;
  tilingOpts.tileSize = opts.tileSize;
  tilingOpts.policy = opts.policy;

  pm.addNestedPass<func::FuncOp>(createAICAutoFusionPass(fusionOpts));
  pm.addNestedPass<func::FuncOp>(createAICAutoTilingPass(tilingOpts));
}

void registerAICAutoTunePasses() {
  static bool registered = false;
  if (registered)
    return;
  registered = true;
  PassRegistration<AICAutoFusionPass>();
  PassRegistration<AICAutoTilingPass>();
}

void registerAICAutoTunePipelines() {
  static bool registered = false;
  if (registered)
    return;
  registered = true;
  PassPipelineRegistration<AICAutoTunePipelineOptions>(
      "aic-auto-tune-pipeline",
      "Compose aic-auto-fusion and aic-auto-tiling passes",
      [](OpPassManager &pm, const AICAutoTunePipelineOptions &opts) {
        buildAICAutoTunePipeline(pm, opts);
      });
}

} // namespace mlir::aic
