#!/usr/bin/env bash
set -euo pipefail

mkdir -p docs/diagrams/exported
for source in docs/diagrams/*.mmd; do
  name="$(basename "${source}" .mmd)"
  npx --yes @mermaid-js/mermaid-cli -i "${source}" -o "docs/diagrams/exported/${name}.svg" -b transparent
done
