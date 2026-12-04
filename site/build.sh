#!/usr/bin/env bash
set -euo pipefail

site_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$site_dir/.quartz-runtime"
revision="afebc38b3b7e03ee64917195b2a7375cbee7eaee"

if [[ ! -d "$runtime/.git" ]]; then
  git init -q "$runtime"
  git -C "$runtime" fetch -q --depth 1 https://github.com/jackyzha0/quartz.git "$revision"
  git -C "$runtime" checkout -q FETCH_HEAD
fi

cd "$runtime"
if [[ ! -f node_modules/.package-lock.json ]]; then
  if command -v npm >/dev/null 2>&1; then
    npm ci --no-audit --no-fund
  else
    pnpm dlx npm@11 ci --no-audit --no-fund
  fi
fi

cp "$site_dir/custom.scss" quartz/styles/custom.scss
cp "$site_dir/sidebar-collapse.js" quartz/static/sidebar-collapse.js
git -C "$runtime" checkout -q -- quartz/components/Head.tsx

quartz_node="${QUARTZ_NODE:-node}"
if [[ -z "${QUARTZ_NODE:-}" && -x "$runtime/node" ]]; then
  quartz_node="$runtime/node"
fi

"$quartz_node" "$site_dir/patch-quartz-head.mjs" \
  "$runtime/quartz/components/Head.tsx" \
  "$site_dir/sidebar-collapse.js"

"$quartz_node" quartz/bootstrap-cli.mjs build \
  --config "${QUARTZ_CONFIG:-$site_dir/quartz.config.yaml}" \
  --directory "$site_dir/../Concept Library" \
  --output "$site_dir/public"
