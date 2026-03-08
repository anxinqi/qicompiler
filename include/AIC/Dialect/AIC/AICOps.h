#ifndef AIC_DIALECT_AIC_AICOPS_H
#define AIC_DIALECT_AIC_AICOPS_H

#include "AIC/Dialect/AIC/AICDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "AIC/Dialect/AIC/AICOps.h.inc"

#endif
