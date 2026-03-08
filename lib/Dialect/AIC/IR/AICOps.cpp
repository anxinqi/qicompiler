#include "AIC/Dialect/AIC/AICOps.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace mlir::aic;

static LogicalResult verifyMatmulShape(MatmulOp op) {
  auto lhsTy = dyn_cast<RankedTensorType>(op.getLhs().getType());
  auto rhsTy = dyn_cast<RankedTensorType>(op.getRhs().getType());
  auto resultTy = dyn_cast<RankedTensorType>(op.getResult().getType());

  if (!lhsTy || !rhsTy || !resultTy)
    return op.emitOpError("expects ranked tensor operands/results");
  if (lhsTy.getRank() != 2 || rhsTy.getRank() != 2 || resultTy.getRank() != 2)
    return op.emitOpError("expects 2D tensors for matmul");

  if (lhsTy.isDynamicDim(1) || rhsTy.isDynamicDim(0) || resultTy.isDynamicDim(0) ||
      resultTy.isDynamicDim(1))
    return op.emitOpError("currently requires static dimensions");

  if (lhsTy.getDimSize(1) != rhsTy.getDimSize(0))
    return op.emitOpError("shape mismatch: lhs K must equal rhs K");
  if (lhsTy.getDimSize(0) != resultTy.getDimSize(0) ||
      rhsTy.getDimSize(1) != resultTy.getDimSize(1))
    return op.emitOpError("result shape must be MxN from lhs(MxK) and rhs(KxN)");

  return success();
}

LogicalResult MatmulOp::verify() { return verifyMatmulShape(*this); }

LogicalResult ReluOp::verify() {
  auto inputTy = dyn_cast<RankedTensorType>(getInput().getType());
  auto resultTy = dyn_cast<RankedTensorType>(getResult().getType());

  if (!inputTy || !resultTy)
    return emitOpError("expects ranked tensor input/result");
  if (inputTy != resultTy)
    return emitOpError("requires input and result to have the same tensor type");

  return success();
}

#define GET_OP_CLASSES
#include "AIC/Dialect/AIC/AICOps.cpp.inc"
