from __future__ import annotations

import argparse
import os

from worker.settings import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="worker")
    parser.add_argument("--profile")
    args = parser.parse_args()
    settings = load_settings(args.profile, os.environ)
    print(f"Worker ready ({len(settings)} settings)")


if __name__ == "__main__":
    main()
