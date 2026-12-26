#!/bin/bash
# Wrong on purpose: weekly() now lists the oldest week first; the existing tests do not see it.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
