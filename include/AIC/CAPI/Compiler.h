#ifndef AIC_CAPI_COMPILER_H
#define AIC_CAPI_COMPILER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aic_compiler aic_compiler_t;

enum aic_backend_t {
  AIC_BACKEND_INTERP = 0,
  AIC_BACKEND_NATIVE = 1,
  // Backward-compatible alias.
  AIC_BACKEND_AOT = AIC_BACKEND_NATIVE,
};

enum aic_auto_policy_t {
  AIC_AUTO_POLICY_HEURISTIC = 0,
  AIC_AUTO_POLICY_PROFILE = 1,
};

typedef struct aic_compile_options {
  int backend;
  int enable_fusion;
  int enable_tiling;
  uint32_t tile_size;
  int auto_policy;
  uint32_t profile_warmup;
  uint32_t profile_iters;
} aic_compile_options_t;

aic_compiler_t *aic_compiler_create(void);
void aic_compiler_destroy(aic_compiler_t *compiler);

int aic_compile_from_file(aic_compiler_t *compiler, const char *input_mlir_path,
                          const char *output_path,
                          const aic_compile_options_t *options);
int aic_compile_from_buffer(aic_compiler_t *compiler, const char *mlir_text,
                            const char *output_path,
                            const aic_compile_options_t *options);

const char *aic_compiler_last_error(const aic_compiler_t *compiler);
const char *aic_compiler_get_version(void);

#ifdef __cplusplus
}
#endif

#endif
