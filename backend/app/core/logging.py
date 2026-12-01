"""Structured Logging Configuration.

Configures unified, readable console logging with timestamping, level tracking,
and logger identification across all backend services.
"""

import logging
import sys


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure the root logger with a standardized format.
    
    Args:
        log_level: Minimum severity level string ("DEBUG", "INFO", "WARNING", "ERROR").
        
    Returns:
        Configured root logger instance.
    """
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Avoid duplicate handlers if setup_logging is called multiple times
    if not root_logger.handlers:
        root_logger.addHandler(handler)
    else:
        root_logger.handlers.clear()
        root_logger.addHandler(handler)
        
    # Suppress verbose external HTTP/library logs in normal operation
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    
    return logging.getLogger("production_rag")


def get_logger(name: str = "production_rag") -> logging.Logger:
    """Return a standard application logger instance for the given module name."""
    return logging.getLogger(name)
