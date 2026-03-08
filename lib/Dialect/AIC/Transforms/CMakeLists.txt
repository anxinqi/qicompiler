add_mlir_library(MLIRAICTransforms
  AutoTune.cpp
  LowerAICToLinalg.cpp

  LINK_LIBS PUBLIC
  MLIRAICDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
)

add_dependencies(MLIRAICTransforms AICPassesIncGen)
