#!/usr/bin/env bash
# Studio hosts the shared live session natively only (ADR-0014): its web build carries no MCP
# host, session endpoint or tokio, and no game or player, native or web, links the editor or
# the MCP host. Fails naming the tree and the crate that crossed.
set -euo pipefail
mkdir -p target/boundary
cargo tree --locked -p engine_editor -e normal --target wasm32-unknown-unknown > target/boundary/editor-wasm.txt
cargo tree --locked -p engine -e normal,dev --all-features > target/boundary/engine-native.txt
cargo tree --locked -p engine -e normal,dev --all-features --target wasm32-unknown-unknown > target/boundary/engine-wasm.txt
status=0
check() {
  local tree=$1 pattern=$2
  test -s "$tree" || { echo "::error::$tree is empty"; status=1; return; }
  if grep -oE "$pattern" "$tree" | sort -u | grep -q .; then
    echo "::error::$tree links $(grep -oE "$pattern" "$tree" | sed "s/ v$//" | sort -u | tr '\n' ' ')"
    status=1
  fi
}
check target/boundary/editor-wasm.txt '\b(engine_mcp|engine_session|tokio) v'
check target/boundary/engine-wasm.txt '\b(engine_mcp|engine_session|engine_editor|tokio) v'
check target/boundary/engine-native.txt '\b(engine_mcp|engine_session|engine_editor) v'
exit $status
