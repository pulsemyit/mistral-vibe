#!/bin/bash
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
