#!/usr/bin/env bash
# No implicit execution or custom profiles. See docs/netem-soak.md.
set -euo pipefail
exec python3 -B "$(dirname "$0")/netem_plan.py" "$@"
