#include "AIC/Dialect/AIC/AICOps.h"
#include "AIC/Dialect/AIC/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::aic {
#define GEN_PASS_DEF_LOWERAICTOLINALG

namespace {

static Value createZeroInitTensor(PatternRewriter &rewriter, Location loc,
                                  RankedTensorType tensorTy) {
  Value empty = rewriter.create<tensor::EmptyOp>(loc, tensorTy.getShape(),
                                                 tensorTy.getElementType());
  Value zero =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(tensorTy.getElementType()));
  return rewriter.create<linalg::FillOp>(loc, zero, empty).result();
}

struct LowerMatmulPattern : OpRewritePattern<MatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulOp op,
                                PatternRewriter &rewriter) const override {
    auto resultTy = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultTy)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value init = createZeroInitTensor(rewriter, op.getLoc(), resultTy);
    auto matmul = rewriter.create<linalg::MatmulOp>(
        op.getLoc(), TypeRange{resultTy}, ValueRange{op.getLhs(), op.getRhs()},
        ValueRange{init});
    rewriter.replaceOp(op, matmul->getResults());
    return success();
  }
};

struct LowerReluPattern : OpRewritePattern<ReluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp op,
                                PatternRewriter &rewriter) const override {
    auto resultTy = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultTy)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    const int64_t rank = resultTy.getRank();
    SmallVector<AffineMap> indexingMaps{
        AffineMap::getMultiDimIdentityMap(rank, rewriter.getContext()),
        AffineMap::getMultiDimIdentityMap(rank, rewriter.getContext())};
    SmallVector<utils::IteratorType> iteratorTypes(
        rank, utils::IteratorType::parallel);

    Value init = createZeroInitTensor(rewriter, op.getLoc(), resultTy);
    auto generic = rewriter.create<linalg::GenericOp>(
        op.getLoc(), TypeRange{resultTy}, ValueRange{op.getInput()},
        ValueRange{init}, indexingMaps, iteratorTypes,
        [&](OpBuilder &b, Location loc, ValueRange args) {
          Value zero =
              b.create<arith::ConstantOp>(loc, b.getZeroAttr(resultTy.getElementType()));
          Value pred = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, args[0], zero);
          Value relu = b.create<arith::SelectOp>(loc, pred, args[0], zero);
          b.create<linalg::YieldOp>(loc, relu);
        });

    rewriter.replaceOp(op, generic->getResults());
    return success();
  }
};

struct LowerAICToLinalgPass
    : public PassWrapper<LowerAICToLinalgPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerAICToLinalgPass)

  StringRef getArgument() const final { return "aic-lower-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower aic.matmul/aic.relu ops to linalg";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<LowerMatmulPattern, LowerReluPattern>(&getContext());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createLowerAICToLinalgPass() {
  return std::make_unique<LowerAICToLinalgPass>();
}

void registerAICPasses() {
  PassRegistration<LowerAICToLinalgPass>();
  registerAICAutoTunePasses();
  registerAICAutoTunePipelines();
}

} // namespace mlir::aic
