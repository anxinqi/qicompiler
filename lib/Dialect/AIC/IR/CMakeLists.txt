add_mlir_dialect_library(MLIRAICDialect
  AICDialect.cpp
  AICOps.cpp

  DEPENDS
  AICDialectIncGen
  AICOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
)
