#!/bin/bash
# Wrong on purpose: the profile is read after the environment, and a limit applies last.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
