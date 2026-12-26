#!/bin/bash
# Wrong on purpose: free() is fixed, not merge(), so the booked time is still wrong.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
