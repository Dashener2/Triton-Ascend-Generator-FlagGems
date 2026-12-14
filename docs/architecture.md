# Architecture

## Responsibilities

The plugin has four independent responsibilities:

1. **Candidate generation**: an external agent or model produces `kernel.py` and `reference.py`. The plugin does not depend on KernelGen MCP and does not prescribe a particular model provider.
2. **FlagGems adaptation**: the candidate is checked for the FlagGems pointwise shape where applicable: Triton function, `pointwise_dynamic` promotion, `tl_extra_shim` math primitive, and autograd wrapper. A candidate can intentionally use a lower-level adapter, which is reported as a warning rather than silently accepted.
3. **FlagOS-OP intake**: `manifest.json` is the machine-readable interchange contract. It records semantic identity, reproducible inputs, dtype tolerance, performance sampling, route, and evidence levels.
4. **Runtime evidence**: the selected Ascend environment must provide kernel accuracy, sentinel, performance, registration, and consumer evidence. Missing dependencies produce `blocked` evidence.

## Evidence model

```text
candidate
  -> contract checks (fail/pass)
  -> static Triton checks (fail/pass/warn)
  -> environment discovery (ready/blocked)
  -> kernel evidence (accuracy + sentinel + performance)
  -> op evidence (A1/A2 registration and interception)
  -> framework evidence (C1/C2 consumer)
```

The status is deliberately monotonic: a hard contract failure is `fail`; otherwise an unavailable runtime is `blocked`; only a fully runnable case can be `pass`. The plugin never converts missing runtime evidence into a performance claim.

## First target: A1 standard operators

The initial implementation targets standard PyTorch operators contributed to FlagGems through the A1 ATen route. A2 and vendor-specific routes remain explicit manifest targets and can be added without changing the intake format.

## Container policy

The environment scanner lists local Docker images and CANN/NPU state. Container execution is explicit through the `container` command, with a selected image and mounted case directory recorded by the caller. Automatic image selection or automatic NPU allocation is intentionally not performed by the plugin.
