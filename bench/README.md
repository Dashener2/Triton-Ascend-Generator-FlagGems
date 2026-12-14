# Three-Way Kernel Benchmark

This runner compares three generation paths on the same KernelGenBench-aten operators:

1. `plugin`: OpenCode with the FlagGems Triton-Ascend skill installed.
2. `bare`: OpenCode without the plugin skill or project instructions.
3. `kernelgen`: an externally configured KernelGen command. If the command is unavailable or repeatedly fails, the operator is recorded as skipped and the first two paths continue.

The runner is resumable. Each method/operator pair has a checkpoint under the run directory. Failed attempts are retained, and `--max-retries` controls retries independently for every pair.

## Start

```bash
python3 bench/run_matrix.py \
  --kernelgenbench /home/daizijian/shener/KernelGenBench \
  --run-dir /home/daizijian/shener/kernel_gen/benchmark_runs/overnight_01 \
  --method plugin,bare,kernelgen \
  --max-retries 3 \
  --timeout 1800
```

The `kernelgen` path requires an external command template, for example:

```bash
export FLAGGEMS_KERNELGEN_COMMAND='python3 /path/to/kernelgen_client.py --op {operator} --output {workspace}'
```

The command receives `{operator}`, `{workspace}`, `{prompt}`, and `{attempt}` substitutions. Without it, KernelGen is marked `skipped: not_configured`; this does not stop `plugin` or `bare`.

## Runtime

Generation can run from the host OpenCode installation. Verification is delegated to the configured KernelGenBench verifier command. For Ascend, set `--verify-command` to a command that executes inside the ready NPU container, such as `docker exec npu-eval ...`, or use the wrapper supplied by the deployment environment.

No result is considered successful from generation alone. The report separates generation status, verifier status, FlagGems contract status, and runtime/performance evidence.
