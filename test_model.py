"""Thin root entrypoint for HiT-NeuralGI Stage 1 unit tests & benchmarks.

Delegates directly to ``model.test_model.main()`` so both
``python test_model.py`` and ``python -m model.test_model`` work identically.
"""

from __future__ import annotations

from model.test_model import main

if __name__ == "__main__":
    raise SystemExit(main())
