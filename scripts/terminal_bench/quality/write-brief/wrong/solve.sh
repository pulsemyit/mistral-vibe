#!/bin/bash
# Wrong on purpose: it repeats the growth of the notes; the data says 12%.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
