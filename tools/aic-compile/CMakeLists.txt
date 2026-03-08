add_llvm_executable(aic-compile
  aic-compile.cpp
)

llvm_update_compile_flags(aic-compile)
target_link_libraries(aic-compile
  PRIVATE
  AICCompilerCAPI
)

mlir_check_all_link_libraries(aic-compile)
