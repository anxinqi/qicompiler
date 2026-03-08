add_llvm_executable(aic-runtime
  aic-runtime.cpp
)

llvm_update_compile_flags(aic-runtime)
target_link_libraries(aic-runtime PRIVATE LLVMSupport)
