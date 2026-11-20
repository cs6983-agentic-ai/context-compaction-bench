#!/usr/bin/env bash
# Clone τ²-bench at the pinned commit into ./tau2bench, or verify an existing clone.
# τ² finds its domain data relative to its own source tree, so we install it editable
# from this clone (see [tool.uv.sources] in pyproject.toml and docs/DEVIATIONS.md D1).
set -euo pipefail
TAU2_SHA=96a3ef92329baf908ffe9dfe188cea34e8701d2a
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tau2bench"

if [ ! -e "$DEST" ]; then
  git clone https://github.com/sierra-research/tau2-bench "$DEST"
fi
cd "$DEST"
if [ "$(git rev-parse HEAD)" != "$TAU2_SHA" ]; then
  git fetch --quiet origin
  git checkout --quiet "$TAU2_SHA"
fi
HEAD="$(git rev-parse HEAD)"
if [ "$HEAD" != "$TAU2_SHA" ]; then
  echo "tau2bench is at $HEAD, expected $TAU2_SHA" >&2
  exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "tau2bench has modified tracked files; refusing to use it" >&2
  exit 1
fi
echo "tau2bench OK at $TAU2_SHA"
