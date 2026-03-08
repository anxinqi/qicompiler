# AiCompiler (MLIR Out-of-Tree)

AiCompiler is an MLIR-based AI compiler prototype with dual backends:
- `interp`: compile to `.aicb` and execute with interpreter runtime
- `native`: progressive lowering to LLVM dialect, then emit native shared library (`.dylib`/`.so`)

`aot` remains accepted as a backward-compatible alias for `native`.

Currently supported ops:
- `aic.matmul` (f32, 2D static tensor)
- `aic.relu` (f32, static tensor)

## Build

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
```

## Quick Start

Use `build/out/` for generated files to keep `test/` clean:

```bash
mkdir -p build/out
```

### 1) Interp Backend

```bash
./build/tools/aic-compile/aic-compile --backend=interp ./test/basic.mlir ./build/out/basic.aicb
./build/tools/aic-runtime/aic-runtime ./build/out/basic.aicb
```

### 2) Native Backend (Pure MLIR Progressive Lowering)

```bash
./build/tools/aic-compile/aic-compile --backend=native ./test/basic.mlir ./build/out/basic.dylib
./build/tools/aic-runtime/aic-runtime ./build/out/basic.dylib
```

## Native Lowering Pipeline

`aic-compile --backend=native` runs a progressive lowering pipeline:

1. `aic-lower-to-linalg` (custom dialect to linalg)
2. optional elementwise fusion
3. one-shot bufferization
4. request C wrappers for LLVM ABI interop
5. linalg to loops and tiling/lowering passes
6. convert to LLVM dialect
7. `mlir-translate --mlir-to-llvmir`
8. `clang++ -shared` to final native library

The generated wrapper only bridges MLIR MemRef ABI and does not implement operator math.

## Auto Strategy (Fusion/Tiling)

Auto strategy is pass-based and composable:
- pass: `aic-auto-fusion`
- pass: `aic-auto-tiling`
- pipeline: `aic-auto-tune-pipeline` (compose the two passes)

CLI knobs:
- `--auto-fusion=on|off`
- `--auto-tiling=on|off`
- `--tile-size=N`
- `--auto-policy=heuristic|profile`
- `--profile-warmup=N`
- `--profile-iters=N`

Example (profile-guided):

```bash
./build/tools/aic-compile/aic-compile --backend=native --auto-policy=profile \
  --profile-warmup=5 --profile-iters=50 \
  ./test/basic.mlir ./build/out/basic_profile.dylib
```

## Runtime I/O

```bash
./build/tools/aic-runtime/aic-runtime ./build/out/basic.dylib \
  --input 0:./path/to/input0.bin \
  --input 1:./path/to/input1.bin \
  --output ./path/to/output.bin
```

Input/output are raw `float32` binaries (no header). If no input is provided, runtime generates random inputs.

## Toolchain Overrides

Environment variables:
- `MLIR_TRANSLATE_BIN` (default points to sibling llvm-project build)
- `CXX` (default `clang++`)

## C API

Public C API header:
- `include/AIC/CAPI/Compiler.h`

Minimal APIs:
- `aic_compiler_create` / `aic_compiler_destroy`
- `aic_compile_from_file`
- `aic_compile_from_buffer`
- `aic_compiler_last_error`
- `aic_compiler_get_version`

`aic-compile` is now a thin CLI wrapper over this C API.

## Repository Layout

- `include/`: public headers
- `lib/`: dialect/compiler implementation
- `tools/`: `aic-compile`, `aic-runtime`, `aic-opt`
- `test/`: source test inputs only
- `docs/RELEASE.md`: release checklist

## Current Limitations

- single entry function `@main`
- static shape only
- `f32` tensors only
- small op coverage (`matmul`, `relu`)
