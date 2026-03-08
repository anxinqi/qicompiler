add_mlir_library(AICCompilerCAPI
  CompilerCAPI.cpp

  LINK_LIBS PUBLIC
  AICCodegenPipeline
  MLIRAICDialect
  MLIRFuncDialect
  MLIRParser
)

target_link_libraries(AICCompilerCAPI PRIVATE ${CMAKE_DL_LIBS})
