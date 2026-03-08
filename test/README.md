# Test Directory Policy

`test/` only stores source inputs and small golden data needed for regression tests.

Current source input:
- `basic.mlir`

Compiler/runtime generated artifacts must **not** be committed here, including:
- `*.aicb`
- `*.dylib`, `*.so`, `*.dll`
- `*.meta`
- `*.ll`
- `*.gen.cpp`, `*.wrapper.cpp`
- `*.step1.mlir`, `*.step2.mlir`

Recommended local output directory for ad-hoc runs:
- `build/out/`
