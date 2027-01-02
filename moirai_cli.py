#!/usr/bin/env python3
"""Root script wrapper for Moirai CLI (ensuring sys.path is configured before package import)."""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from moirai.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
