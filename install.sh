#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TARGET=${1:-project}
DEST=${2:-"$PWD"}

case "$TARGET" in
  project)
    mkdir -p "$DEST/.opencode/skills/flaggems-triton-ascend" "$DEST/.agents/skills/flaggems-triton-ascend"
    cp "$ROOT/skills/flaggems-triton-ascend/SKILL.md" "$DEST/.opencode/skills/flaggems-triton-ascend/SKILL.md"
    cp "$ROOT/skills/flaggems-triton-ascend/SKILL.md" "$DEST/.agents/skills/flaggems-triton-ascend/SKILL.md"
    ;;
  opencode)
    DEST=${2:-"$PWD/.opencode/skills"}
    mkdir -p "$DEST/flaggems-triton-ascend"
    cp "$ROOT/skills/flaggems-triton-ascend/SKILL.md" "$DEST/flaggems-triton-ascend/SKILL.md"
    ;;
  codex)
    DEST=${2:-"$HOME/.agents/skills"}
    mkdir -p "$DEST/flaggems-triton-ascend"
    cp "$ROOT/skills/flaggems-triton-ascend/SKILL.md" "$DEST/flaggems-triton-ascend/SKILL.md"
    ;;
  claude)
    DEST=${2:-"$HOME/.claude/skills"}
    mkdir -p "$DEST/flaggems-triton-ascend"
    cp "$ROOT/skills/flaggems-triton-ascend/SKILL.md" "$DEST/flaggems-triton-ascend/SKILL.md"
    ;;
  *)
    printf 'usage: %s [project|opencode|codex|claude] [destination]\n' "$0" >&2
    exit 2
    ;;
esac

printf 'installed flaggems-triton-ascend skill to %s\n' "$DEST"
