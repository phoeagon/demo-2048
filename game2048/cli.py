"""Interactive terminal CLI for playing the 2048.io-faithful engine."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from .engine import DEFAULT_SIZE, Action, Game2048

KEY_TO_ACTION: dict[str, Action] = {
    "w": Action.UP,
    "k": Action.UP,
    "d": Action.RIGHT,
    "l": Action.RIGHT,
    "s": Action.DOWN,
    "j": Action.DOWN,
    "a": Action.LEFT,
    "h": Action.LEFT,
    "\x1b[A": Action.UP,
    "\x1b[C": Action.RIGHT,
    "\x1b[B": Action.DOWN,
    "\x1b[D": Action.LEFT,
}

CONTROLS_TEXT = (
    "Controls: Arrow keys / WASD / Vim (hjkl) to move, "
    "'c' continue after 2048, 'r' restart, 'q' quit"
)


def _read_key_tty() -> str:
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            return ch + seq
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _read_command() -> str:
    if sys.stdin.isatty():
        return _read_key_tty()
    line = sys.stdin.readline()
    if not line:
        return "q"
    return line.strip()


def _clear_screen() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="game2048",
        description="Play a terminal version of 2048 matching https://2048.io/ rules.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help="Board dimension (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible games.",
    )
    parser.add_argument(
        "--keep-playing",
        action="store_true",
        help="Automatically continue playing after reaching 2048.",
    )
    args = parser.parse_args(argv)

    game = Game2048(size=args.size, seed=args.seed, keep_playing=args.keep_playing)
    while True:
        _clear_screen()
        print(game.render_ascii())
        print(CONTROLS_TEXT)
        raw = _read_command()
        key = raw if raw.startswith("\x1b") else raw.lower()

        if key in ("q", "\x03"):
            return 0
        if key == "r":
            game.reset()
            continue
        if key == "c":
            game.continue_playing()
            continue
        action = KEY_TO_ACTION.get(key)
        if action is not None:
            game.move(action)
