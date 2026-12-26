#!/bin/bash
# Wrong on purpose: it keeps the first figures of the notes, corrected further down.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
