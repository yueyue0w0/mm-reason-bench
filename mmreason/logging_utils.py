"""Logging helpers. Just a thin wrapper so we get consistent format."""
import logging
import sys
from pathlib import Path


_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str = "mmreason", level: int = logging.INFO,
               logfile: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
    logger.addHandler(sh)

    if logfile is not None:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
        logger.addHandler(fh)

    logger.propagate = False
    return logger
