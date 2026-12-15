# FlagGems Triton-Ascend Generator

This is an independent Agent plugin built around the FlagGems operator shape and the FlagOS-OP intake contract. It does not call KernelGen MCP. An installed `AGENTS.md` and `SKILL.md` teach OpenCode, Codex, Claude-compatible Agents, and similar clients how to interpret natural-language migration requests; the bundled CLI provides deterministic intake, static checks, environment discovery, and runtime execution.

## Design boundary

- FlagGems compatibility is represented by `manifest.json`, an operator entrypoint, and an optional registration module.
- FlagOS-OP intake is the interchange format: `intake/cases/<name>/manifest.json`, `kernel.py`, and `reference.py`.
- Triton-Ascend compilation, accuracy, sentinel, and performance are runtime gates. The plugin reports `blocked` when the environment is unavailable and never fabricates measurements.
- Generation is provider-neutral. A future LLM provider writes a kernel candidate; this plugin validates, wraps, and iterates the candidate.

## Install Into An Agent Project

```bash
bash init.sh project opencode /absolute/path/to/project
bash init.sh project codex /absolute/path/to/project
bash init.sh project claude /absolute/path/to/project
```

Restart the Agent client after installing. Then ask naturally:

```text
把 gpu_kernel.py 迁移成符合 FlagGems 规范的 Triton-Ascend 算子，
参考实现是 reference.py，目标走 A1，并在 Ascend 容器中验证。
```

The Agent should create and preserve `source_nvidia.py`, generate `kernel.py`, write `migration_plan.md`, scaffold the FlagOS-OP manifest, and run the validator/runtime gates.

## CLI Usage

### CANNBot integration

Install CANNBot `triton-op-generator` into the target project first, then install this Skill and the Python package. In the project run `python3 -m flaggems_triton_ascend_generator cannbot prepare` on the host. This materializes the installed skills locally under `.cannbot/flaggems-runtime` for bind mounts; keep these external assets out of git. Use Python 3.10+ with the knowledge project's dependencies and the same mounted project in the Ascend container. Set `CANNBOT_KNOWLEDGE_ROOT` for a non-default checkout.

```bash
python3 -m flaggems_triton_ascend_generator optimize CASE --no-scale --output RUN
python3 -m flaggems_triton_ascend_generator cannbot loop --run RUN --platform a3
```

The [Agent workflow](skills/flaggems-triton-ascend/SKILL.md) consumes `request.json` and resumes with `--proposal FILE`. For unattended use `--proposer /absolute/executable` instead: it receives request and output JSON paths and must implement the same Skill protocol. The CLI does not include an LLM. A request awaiting a proposal is not completion. `--rounds` caps total trials of optimization points (default 50). Use a fresh RUN after completion. `scan`, `ir`, `sim` and `archive` can also run separately with `--run RUN`; scan needs `--platform`, diagnostics accept `--case-index` and simulator `--soc`. Local experience in `.cannbot/flaggems-experience` is retrieved by op/device. Runtime artifacts stay local.

Inside the selected Ascend container, from the repo root:

```bash
PYTHONPATH=src:$PYTHONPATH python3 -m flaggems_triton_ascend_generator optimize examples/atanh --output runs/atanh-01 --target 1.0
```

`optimize` runs standalone, out-of-place tensor forwards in isolated processes (default timeout 300s per trial). It requires the Ascend `NPULauncher` interface. Supply extra structural variants with repeated `--candidate FILE`. It scans supported host block assignments and FlagGems dataclass tile configurations; `--no-scale` disables scanning. The host Agent handles structural rewrites via the [Skill](skills/flaggems-triton-ascend/SKILL.md).

`inputs` describes positional arguments, not separate cases. Optional `matrix.json` is a list of such lists, with optional `values` and `transpose` on tensors. Include every required performance shape in the matrix; without it unary `perf.shape` is appended automatically. The reference is timed directly, so use native PyTorch for a native ratio. Four alternating synchronized batches measure end-to-end latency including wrapper and launcher instrumentation, not profiler kernel time.

Use `--evaluator /path/to/triton-op-generator/workflows/evaluate_performance.py` to run the installed CANNBot scorer, or use the built-in geometric mean / `--policy each_required_case` minimum. Inspect `summary.json` for `target_reached` even on exit 0. `best.py` is rechecked and may be the unchanged baseline. Each `iter_*` retains source, logs and successful gate evidence. These direct forward checks do not certify ATen dispatch, backward or consumer integration.

Create a case from a kernel and reference:

```bash
python3 -m flaggems_triton_ascend_generator scaffold \
  --name atanh \
  --kernel path/to/kernel.py \
  --reference path/to/reference.py \
  --output intake/cases/atanh
```

Validate the case:

```bash
python3 -m flaggems_triton_ascend_generator validate intake/cases/atanh
```

Run environment discovery:

```bash
python3 -m flaggems_triton_ascend_generator env --json
```

Run a command in an explicitly selected Ascend image. The case directory is mounted at `/workspace`; `--dry-run` prints the exact command without starting a container:

```bash
python3 -m flaggems_triton_ascend_generator container \
  --image flagrt/ascend-operator-runtime:2.0.0-flagtree3.5-routeA-cann9.0-py311-torch2.10-arm64 \
  --case intake/cases/atanh \
  --dry-run -- python3 -m pytest
```

The plugin does not select or start a container automatically. Image selection is part of the recorded device profile and must be explicit.

If a compatible NPU container is already running, reuse it instead of starting a second container:

```bash
python3 -m flaggems_triton_ascend_generator container \
  --existing npu-eval \
  --case intake/cases/atanh -- \
  python3 -c "import torch, torch_npu, triton; print(torch.npu.is_available())"
```

The validator is intentionally usable without PyTorch, Triton, or `jsonschema`; runtime checks become explicit `blocked` evidence when dependencies are absent.

## Contract

The generated intake manifest follows `FlagOS-OP/intake/manifest.schema.json`: source, semantic op, kernel/reference entrypoints, reproducible inputs, dtype-specific tolerance, perf settings, framework route, and target levels.
