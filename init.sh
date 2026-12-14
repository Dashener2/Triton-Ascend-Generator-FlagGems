#!/usr/bin/env bash
set -euo pipefail

# Install this standalone plugin in the same style as cannbot project plugins.
# Usage: bash init.sh project <opencode|codex|claude> <absolute-project-dir>

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MODE=${1:-project}
TOOL=${2:-opencode}
PROJECT=${3:-$PWD}

if [ "$MODE" != "project" ]; then
    printf 'usage: %s project <opencode|codex|claude> <project-dir>\n' "$0" >&2
    exit 2
fi

case "$TOOL" in
  opencode)
    SKILL_ROOT="$PROJECT/.opencode/skills"
    mkdir -p "$SKILL_ROOT"
    cp -R "$ROOT/skills/flaggems-triton-ascend" "$SKILL_ROOT/"
    ;;
  codex)
    SKILL_ROOT="$PROJECT/.agents/skills"
    mkdir -p "$SKILL_ROOT"
    cp -R "$ROOT/skills/flaggems-triton-ascend" "$SKILL_ROOT/"
    ;;
  claude)
    SKILL_ROOT="$PROJECT/.claude/skills"
    mkdir -p "$SKILL_ROOT"
    cp -R "$ROOT/skills/flaggems-triton-ascend" "$SKILL_ROOT/"
    ;;
  *)
    printf 'unsupported tool: %s\n' "$TOOL" >&2
    exit 2
    ;;
esac

# AGENTS.md is the portable project-level orchestration contract. Preserve an
# existing file and append only when the marker block is absent.
if [ ! -f "$PROJECT/AGENTS.md" ]; then
    cp "$ROOT/AGENTS.md" "$PROJECT/AGENTS.md"
elif ! grep -q 'flaggems-triton-ascend-generator:start' "$PROJECT/AGENTS.md"; then
    {
        printf '\n'
        cat "$ROOT/AGENTS.md"
    } >> "$PROJECT/AGENTS.md"
fi

printf 'installed flaggems-triton-ascend-generator for %s in %s\n' "$TOOL" "$PROJECT"
