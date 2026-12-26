#!/bin/bash
# Wrong on purpose: it adds up to 100, but ledger is critical too and gets 10.
set -e
cp -r "$(dirname "$0")/app/." "${APP_DIR:-/app}/"
