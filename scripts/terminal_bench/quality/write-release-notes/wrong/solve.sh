#!/bin/bash
# Wrong on purpose: it announces --watch, which a later commit takes back.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
