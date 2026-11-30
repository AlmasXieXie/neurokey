"""Точка входа приложения neurokey."""

from __future__ import annotations

import sys

from gui.app import run_app


def main() -> int:
    """Запустить приложение.

    Returns:
        Код возврата процесса.
    """
    try:
        run_app()
    except NotImplementedError as exc:
        print(f"Функция пока не реализована: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())