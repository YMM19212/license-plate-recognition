"""Logging helpers used by command line scripts."""

from __future__ import annotations

import logging
import sys


def setup_logger(name: str = "plate_recognition", level: str = "INFO") -> logging.Logger:
    """Create a stdout logger with a compact formatter."""
    logger = logging.getLogger(name)
    if logger.handlers:
        logger.setLevel(level.upper())
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger

