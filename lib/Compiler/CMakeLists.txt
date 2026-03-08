add_mlir_library(AICCodegenPipeline
  CodegenPipeline.cpp

  LINK_LIBS PUBLIC
  MLIRAICTransforms
  MLIRAICDialect
  MLIRAffineToStandard
  MLIRAffineTransforms
  MLIRArithToLLVM
  MLIRBufferizationTransforms
  MLIRControlFlowToLLVM
  MLIRControlFlowTransforms
  MLIRFuncToLLVM
  MLIRFuncDialect
  MLIRLLVMIRTransforms
  MLIRLinalgTransforms
  MLIRMemRefToLLVM
  MLIRMemRefTransforms
  MLIRParser
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFToControlFlow
  MLIRSCFTransforms
  MLIRTensorTransforms
  MLIRTransforms
)
