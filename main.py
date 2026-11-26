"""Punto de entrada principal de FaceGate AI."""

from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_src_path() -> None:
    project_root = Path(__file__).resolve().parent
    src_dir = project_root / "src"
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def main() -> int:
    _bootstrap_src_path()
    from facegate.presentation.cli_app import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
