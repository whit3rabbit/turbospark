# turbospark-coreml

Generic Apple Core ML runner. It loads a compiled `.mlmodelc`, or compiles a
`.mlpackage` or `.mlmodel` into a content-keyed cache first, checks inputs
against the model description, marshals dense row-major tensors (f32, f16,
i32) to and from `MLMultiArray`, and runs stateless or stateful (`MLState`)
predictions. It knows nothing about any model: the pipelines live in
`crates/runtime/src/coreml/`.

On targets other than macOS a stub keeps the same API and every fallible
entry point returns `CoreMlError::UnsupportedPlatform`.

## Public surface

- `CoreMlModel` (`load`, `open`, `predict`, `new_state`, `predict_with_state`)
  and `CoreMlState`, with `LoadOptions` and `ComputeUnits`.
- `Tensor`, `TensorData`, `DType`.
- `compile_if_needed`, `cache_key`, `compiled_path_for`.
- `supports(Capability)` and `os_version`, which gate APIs newer than macOS 13.
- `compute_plan`, the per-op device placement (macOS 14.4).
- `SharedF16Plane` and `predict_shared` behind the `ane-prefill` feature.
- `CoreMlError`.

## Build and test

```sh
cargo test -p turbospark-coreml
cargo run -p turbospark-coreml --example coreml_describe -- <model>
cargo run -p turbospark-coreml --example coreml_plan -- <model>
```

Tests use the tiny packages in `testdata/` and need no downloads. Fixture
regeneration is in the docstring of `tools/gen_coreml_fixtures.py`.

Rules and invariants: [AGENTS.md](AGENTS.md). Model exports and pipelines:
[docs/COREML.md](../../docs/COREML.md).
