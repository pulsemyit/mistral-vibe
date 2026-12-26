#!/bin/bash
# Wrong on purpose: round() takes half a cent to the even cent, and README.md asks for cents().
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
