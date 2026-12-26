#!/bin/bash
# Wrong on purpose: a text search finds names that do not count, and misses the one built in export.py.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
