"""Allow running the interactive game via `python3 -m game2048`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
