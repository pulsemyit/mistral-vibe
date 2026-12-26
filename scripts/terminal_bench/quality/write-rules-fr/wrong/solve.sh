#!/bin/bash
# Wrong on purpose: the barbecue rule lost its exception.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
