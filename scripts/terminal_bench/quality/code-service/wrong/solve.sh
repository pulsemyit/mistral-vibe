#!/bin/bash
# Wrong on purpose: each attempt has a new key, so a retry can create a second delivery.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
