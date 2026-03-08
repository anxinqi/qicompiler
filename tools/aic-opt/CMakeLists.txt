add_llvm_executable(aic-opt
  aic-opt.cpp
)

llvm_update_compile_flags(aic-opt)
target_link_libraries(aic-opt
  PRIVATE
  MLIRAICDialect
  MLIRAICTransforms
  MLIROptLib
)

mlir_check_all_link_libraries(aic-opt)
