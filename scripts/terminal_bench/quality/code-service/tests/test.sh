#!/bin/bash
# Scores 1 when every check of verify.py passes. The variables serve the tests of this tool.
out="${VERIFIER_DIR:-/logs/verifier}"
mkdir -p "$out"
score=0
python3 -IB "$(dirname "$0")/verify.py" -v 2>&1 && score=1
echo "$score" > "$out/reward.txt"
