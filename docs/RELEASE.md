# Release Checklist

## 1. Environment

- LLVM/MLIR is available and compatible with this repository.
- `cmake` and `ninja` are installed.
- `clang++` is available for native shared library linking.

## 2. Clean Build

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
```

## 3. Smoke Tests

### Interp path

```bash
./build/tools/aic-compile/aic-compile --backend=interp ./test/basic.mlir ./build/out/basic.aicb
./build/tools/aic-runtime/aic-runtime ./build/out/basic.aicb
```

### Native path (heuristic)

```bash
./build/tools/aic-compile/aic-compile --backend=native --auto-policy=heuristic \
  ./test/basic.mlir ./build/out/basic_heur.dylib
./build/tools/aic-runtime/aic-runtime ./build/out/basic_heur.dylib
```

### Native path (profile-guided)

```bash
./build/tools/aic-compile/aic-compile --backend=native --auto-policy=profile \
  --profile-warmup=3 --profile-iters=20 \
  ./test/basic.mlir ./build/out/basic_profile.dylib
./build/tools/aic-runtime/aic-runtime ./build/out/basic_profile.dylib
```

## 4. Pass/Pipeline Visibility

```bash
./build/tools/aic-opt/aic-opt --help | rg "aic-auto-fusion|aic-auto-tiling|aic-auto-tune-pipeline"
```

Expect entries:
- `--aic-auto-fusion`
- `--aic-auto-tiling`
- `--aic-auto-tune-pipeline`

## 5. Repository Hygiene

- `test/` only keeps source/golden inputs, not generated artifacts.
- No local machine-specific paths in committed docs.
- README usage examples are up to date with current CLI flags.

## 6. Release Artifact Suggestions

- Binaries:
  - `aic-compile`
  - `aic-runtime`
  - `aic-opt`
- Docs:
  - `README.md`
  - `docs/RELEASE.md`
- Minimal example:
  - `test/basic.mlir`
