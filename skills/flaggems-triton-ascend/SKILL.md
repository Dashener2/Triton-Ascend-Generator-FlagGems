---
name: flaggems-triton-ascend
description: Use when asked to convert a NVIDIA/CUDA Triton kernel or PyTorch operator into a Triton-Ascend implementation that follows FlagGems and FlagOS-OP conventions, including code generation, intake manifests, accuracy, sentinel, registration, and performance validation.
compatibility: Requires Python 3.8+. Runtime validation requires an Ascend environment with torch, torch_npu, triton-ascend, CANN, or an explicitly selected compatible container.
metadata:
  target_framework: flaggems
  target_dsl: triton_ascend
  intake_contract: FlagOS-OP
---

# FlagGems Triton-Ascend Generator

Use this skill for requests such as:

- "把这个 NVIDIA Triton kernel 改成 Ascend 版本"
- "生成符合 FlagGems 规范的 Triton-Ascend 算子"
- "将 CUDA Triton 算子迁移到昇腾并验证"
- "为 FlagGems 增加一个算子"

This skill is independent of KernelGen MCP. It uses the current Agent to perform the semantic rewrite and uses the bundled CLI for reproducible intake, static contract checks, environment discovery, and runtime evidence.

## Required workflow

1. Identify the source kind:
   - NVIDIA Triton source: preserve it as `source_nvidia.py`; use it as an algorithm reference, never as an Ascend oracle.
   - PyTorch/reference source: preserve it as `reference.py`; it is the semantic oracle.
   - If only a kernel is supplied and semantics are ambiguous, ask for or construct a reference before coding.
2. Inspect the source for CUDA-specific assumptions: `num_warps`, `num_stages`, `num_ctas`, CUDA layouts, warp-level operations, atomics, device guards, and unsupported math intrinsics.
3. Inspect the target FlagGems shape:
   - standard pointwise operators use a Triton function plus `pointwise_dynamic` where applicable;
   - math functions should use `tl_extra_shim` when the target backend supplies the primitive;
   - differentiable operators use the repository's autograd wrapper;
   - standard torch operators target A1/ATen; fused operators target A2 only when explicitly requested.
4. Generate an Ascend implementation. Keep all numerical work in Triton kernels, use fp32 intermediates where the reference contract requires them, preserve dtype behavior, use contiguous/tail-safe accesses, and remove NVIDIA-only launch parameters.
5. Generate or update the FlagOS-OP intake case:

```text
intake/cases/<op>/
  manifest.json
  source_nvidia.py       # when provided
  kernel.py              # generated Ascend/FlagGems candidate
  reference.py           # semantic oracle
  migration_plan.md
```

6. Run the bundled static validator:

```bash
python3 -m flaggems_triton_ascend_generator validate intake/cases/<op>
```

7. If runtime is blocked, run environment discovery and select a real image explicitly:

```bash
python3 -m flaggems_triton_ascend_generator env --json
python3 -m flaggems_triton_ascend_generator container --image <image> --case intake/cases/<op> --dry-run -- python3 -c "import torch, torch_npu, triton"
```

8. With runtime available, execute kernel accuracy, sentinel, registration/interception, and performance tests. Record every result in the case report. Never claim accuracy or speedup from static checks.
9. On failure, classify it as contract, compilation, accuracy, performance, registration, or environment; update the candidate and repeat only the relevant gate.

## FlagGems rules

- The PyTorch reference defines semantics; the NVIDIA kernel defines an implementation hint.
- Do not blindly translate CUDA launch metadata to Ascend.
- Do not leave a PyTorch fallback in the generated implementation.
- Do not hide device-specific behavior in a generic CUDA-only helper.
- Use FlagGems naming, wrapper, promotion, and autograd conventions when the operator belongs to the standard library.
- Preserve `source_nvidia.py` and the migration trace for review.

## Delivery rule

The final response must link the generated Ascend kernel, reference, manifest, migration trace, validation report, and runtime evidence. A result with no hardware evidence is `blocked`, not `success`.
