set(LLVM_TARGET_DEFINITIONS AICOps.td)
mlir_tablegen(AICOps.h.inc -gen-op-decls)
mlir_tablegen(AICOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(AICOpsIncGen)

set(LLVM_TARGET_DEFINITIONS AICOps.td)
mlir_tablegen(AICDialect.h.inc -gen-dialect-decls -dialect=aic)
mlir_tablegen(AICDialect.cpp.inc -gen-dialect-defs -dialect=aic)
add_public_tablegen_target(AICDialectIncGen)

add_subdirectory(Transforms)
