import logging
from typing import Union


def initialize_logging(loglevel: Union[int, str] = logging.DEBUG):
    """Initialize logging module.
    Args:
        loglevel: Desired logging level (default: logging.DEBUG)

    Example:
        >>> import log
        >>> log.initialize_logging("info")
    """
    if isinstance(loglevel, int):
        numeric_level = loglevel
    else:
        numeric_level = getattr(logging, loglevel.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError("Invalid log level: %s" % loglevel)

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        encoding="utf-8",
    )
    logging.info("Logging initialized at %s level", logging.getLevelName(numeric_level))


def _get_logger(name: str) -> logging.Logger:
    """Helper function to get a logger by name."""
    return logging.getLogger(name)
