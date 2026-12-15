#!/bin/zsh
set -euo pipefail
cd "${0:A:h}/.."

export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
(cd studio_web/web && npm run build)

if [[ -f studio_web/macos_app/touchid_auth.swift ]]; then
  swiftc -O -framework LocalAuthentication -framework Foundation \
    studio_web/macos_app/touchid_auth.swift -o studio_web/macos_app/touchid_auth
fi

# Sync main & copy branches when called with --commit "msg"
if [[ "${1:-}" == "--commit" && -n "${2:-}" ]]; then
  git add -A
  if ! git diff --cached --quiet; then
    git commit -m "$2"
  fi
  CUR=$(git branch --show-current)
  if [[ "$CUR" != "main" ]]; then
    git checkout main
    git merge --ff-only "$CUR" || git merge --no-edit "$CUR"
  fi
  git branch -f dev main
  for br in codex/COPY-007 gemini/COPY-007; do
    if git show-ref --verify --quiet "refs/heads/$br"; then
      git branch -f "$br" main 2>/dev/null || true
    fi
  done
  echo "SYNCED_TO_MAIN: $(git rev-parse --short main)"
fi
