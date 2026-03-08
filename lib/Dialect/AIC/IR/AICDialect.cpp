#include "AIC/Dialect/AIC/AICDialect.h"
#include "AIC/Dialect/AIC/AICOps.h"

#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace mlir::aic;

#include "AIC/Dialect/AIC/AICDialect.cpp.inc"

void AICDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "AIC/Dialect/AIC/AICOps.cpp.inc"
      >();
}
