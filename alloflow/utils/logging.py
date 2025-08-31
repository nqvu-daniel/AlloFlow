"""Logging configuration for AlloFlow."""

import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional

import structlog


def setup_logging(
    level: str = "INFO",
    structured: bool = True,
    correlation_ids: bool = True,
    log_file: Optional[str] = None,
) -> None:
    """Set up logging configuration for AlloFlow.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        structured: Whether to use structured JSON logging
        correlation_ids: Whether to include correlation IDs
        log_file: Optional log file path
    """
    
    # Configure standard logging
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    
    if structured:
        # Use structured logging
        console_handler.setFormatter(
            logging.Formatter(
                fmt='{"timestamp": "%(asctime)s", "level": "%(levelname)s", '
                    '"logger": "%(name)s", "message": "%(message)s"}'
            )
        )
    else:
        # Use standard logging
        console_handler.setFormatter(
            logging.Formatter(
                fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        )
    
    handlers.append(console_handler)
    
    # File handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        
        if structured:
            file_handler.setFormatter(
                logging.Formatter(
                    fmt='{"timestamp": "%(asctime)s", "level": "%(levelname)s", '
                        '"logger": "%(name)s", "message": "%(message)s"}'
                )
            )
        else:
            file_handler.setFormatter(
                logging.Formatter(
                    fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
            )
        
        handlers.append(file_handler)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        handlers=handlers,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )
    
    # Configure structlog if using structured logging
    if structured:
        processors = [
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
        ]
        
        if correlation_ids:
            processors.append(structlog.contextvars.merge_contextvars)
        
        processors.extend([
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer(),
        ])
        
        structlog.configure(
            processors=processors,
            wrapper_class=structlog.stdlib.BoundLogger,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )
    
    # Set log levels for noisy libraries
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    
    logger = logging.getLogger("alloflow")
    logger.info(f"Logging configured: level={level}, structured={structured}")


def get_correlation_id() -> Optional[str]:
    """Get current correlation ID if available."""
    try:
        import contextvars
        correlation_var = contextvars.ContextVar('correlation_id', default=None)
        return correlation_var.get()
    except Exception:
        return None


def set_correlation_id(correlation_id: str) -> None:
    """Set correlation ID for current context."""
    try:
        import contextvars
        correlation_var = contextvars.ContextVar('correlation_id', default=None)
        correlation_var.set(correlation_id)
    except Exception:
        pass