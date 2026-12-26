#!/bin/bash
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
cd "${APP_DIR:-/app}"
rm backups/2025-11-20.tar backups/2025-11-28.tar
