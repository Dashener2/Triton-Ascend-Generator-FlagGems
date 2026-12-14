# Agent integration

The repository has two deliberately separate layers:

```text
Agent skill: natural-language trigger, source analysis, Ascend rewrite, iteration decisions
Plugin CLI: intake scaffold, manifest checks, environment discovery, container execution, reports
```

Install for a project:

```bash
bash install.sh project /path/to/project
```

Install for OpenCode only:

```bash
bash install.sh opencode /path/to/project/.opencode/skills
```

Install for Codex or compatible Agents:

```bash
bash install.sh codex "$HOME/.agents/skills"
```

After installation, ask the Agent naturally:

```text
把 /path/to/gpu_kernel.py 迁移成符合 FlagGems 规范的 Triton-Ascend 算子。
参考实现是 /path/to/reference.py，目标走 A1，使用 Ascend Docker 镜像验证。
```

The Agent should create an intake case, preserve the GPU source, generate `kernel.py`, write `migration_plan.md`, invoke the CLI validator, then run runtime gates when a selected environment is ready.

For OpenCode, the skill loader scans `.opencode/skills/**/SKILL.md`. For Codex-style Agents, the same file can be copied to `.agents/skills/**/SKILL.md`. No MCP server is required.
