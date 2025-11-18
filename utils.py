"""
Utility functions for the agent system
"""
import logging
import os
from datetime import datetime


def setup_logging(log_dir='./logs', log_level=logging.INFO):
    """
    Setup logging configuration for the agent system
    
    Args:
        log_dir: Directory to store log files
        log_level: Logging level
    """
    # Create logs directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'agent_run_{timestamp}.log')
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")
    
    return logger


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a value as percentage"""
    return f"{value * 100:.{decimals}f}%"


def format_currency(value: float, decimals: int = 2) -> str:
    """Format a value as currency"""
    return f"${value:,.{decimals}f}"


def print_dict(d: dict, indent: int = 0):
    """Pretty print a dictionary"""
    for key, value in d.items():
        print('  ' * indent + str(key) + ':', end=' ')
        if isinstance(value, dict):
            print()
            print_dict(value, indent + 1)
        else:
            print(value)
