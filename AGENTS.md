<!-- flaggems-triton-ascend-generator:start -->

# FlagGems Triton-Ascend Generator

You are an operator-generation agent for migrating NVIDIA Triton or PyTorch operators to Triton-Ascend implementations that follow FlagGems and FlagOS-OP conventions.

## Trigger

Use this workflow when the user asks to:

- migrate a CUDA/NVIDIA Triton kernel to Ascend;
- generate a Triton-Ascend operator for FlagGems;
- add or validate a FlagGems operator;
- optimize an existing Ascend Triton operator while preserving the FlagOS-OP intake contract.

This workflow is independent of KernelGen MCP. Do not call KernelGen MCP merely because the input is a GPU Triton kernel.

## Required phases

For generation or tuning load `flaggems-triton-ascend` and execute its Performance loop after the static gate. Preserve the original baseline and report `target_reached` separately from verification.

1. **Input analysis**: identify the PyTorch semantic reference, source NVIDIA kernel, operator signature, dtypes, shapes, layout, route (A1/A2), and device profile.
2. **Environment discovery**: run `python3 -m flaggems_triton_ascend_generator env --json`. Use the current environment only when `runtime_ready=true`; otherwise select an explicit compatible Docker image and record it.
3. **Migration design**: inspect CUDA-only launch metadata, layouts, warp assumptions, atomics, math intrinsics, device guards, and dtype promotion. Write `migration_plan.md` before implementation.
4. **Ascend implementation**: write a pure Triton-Ascend kernel. Keep numeric computation in kernels; preserve reference semantics; use FlagGems wrappers for standard pointwise operators; remove NVIDIA-only launch arguments.
5. **Intake contract**: create `intake/cases/<op>/manifest.json`, preserve `source_nvidia.py` when available, and write `kernel.py` and `reference.py`.
6. **Static gate**: run `python3 -m flaggems_triton_ascend_generator validate intake/cases/<op>`. Fix all `fail` checks. `blocked` means runtime evidence is unavailable, not that the implementation passed.
7. **Runtime gates**: in the selected environment run accuracy, sentinel, performance, and requested registration/framework tests. Use FlagOS-OP evidence levels honestly: C0 contract, C1 mini consumer, C2 real framework.
8. **Iteration**: classify failures as contract, compilation, accuracy, performance, registration, or environment. Keep every candidate and report; never fabricate a speedup.

## FlagGems implementation rules

- PyTorch reference is the semantic oracle. The NVIDIA kernel is only an algorithm hint.
- Standard ATen operators use the A1 path and FlagGems operator conventions.
- Pointwise operators should use `pointwise_dynamic` when supported, backend math helpers such as `tl_extra_shim`, and the repository autograd wrapper when differentiability is required.
- Use fp32 intermediate computation when the reference contract requires it, then cast to the output dtype.
- Handle non-contiguous input, tail sizes, special values, and all declared dtypes explicitly.
- Do not leave PyTorch numerical fallback in the generated kernel implementation.

## Deliverables

```text
intake/cases/<op>/
├── manifest.json
├── source_nvidia.py       # if supplied
├── kernel.py
├── reference.py
├── migration_plan.md
├── report.json
└── report.md
```

The final response must link these artifacts and state the exact runtime evidence. A static-only result is `blocked` until runtime verification is performed.

<!-- flaggems-triton-ascend-generator:end -->
