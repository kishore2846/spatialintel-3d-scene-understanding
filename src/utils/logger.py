"""Structured logging and phase timing utilities."""
from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from typing import Iterator


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger without attaching duplicate stream handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger


@contextmanager
def phase_timer(logger: logging.Logger, label: str) -> Iterator[None]:
    """Log the start and elapsed wall-clock duration of a pipeline stage."""
    logger.info(f"[START] {label}")
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        logger.info(f"[DONE]  {label} ({elapsed:.2f}s)")
