#!/usr/bin/env bash
# Run the zero-sink-tokens unit tests.
# Usage:
#   bash run_tests.sh          # run with unittest
#   bash run_tests.sh --pytest # run with pytest (if installed)
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--pytest" ]]; then
    python -m pytest tests/test_zero_sink_tokens.py -v
else
    python -m unittest tests.test_zero_sink_tokens -v
fi
