"""Stdout + training.log tee. Best-effort — never raises out."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(output_path: Path) -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    try:
        output_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(output_path / "training.log")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError as e:
        logging.getLogger(__name__).warning(
            "Could not open training.log for writing: %s; continuing with stdout only", e
        )
