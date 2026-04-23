import os
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_amazon_electronics(filepath: str, nrows: int = None) -> pd.DataFrame:
    """
    Loads the Amazon Electronics JSONL dataset.
    
    Args:
        filepath (str): Path to the .jsonl.gz file.
        nrows (int): Number of rows to load.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    logger.info(f"Loading {nrows} rows from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at: {filepath}")
        
    try:
        df = pd.read_json(filepath, lines=True, compression="gzip", nrows=nrows)
        logger.info(f"Successfully loaded {len(df)} rows from Amazon Electronics dataset.")
        return df
    except Exception as e:
        logger.error(f"Error loading Amazon Electronics dataset: {e}")
        raise

def load_deceptive_opinions(filepath: str) -> pd.DataFrame:
    """
    Loads the Deceptive Opinion Spam dataset.
    
    Args:
        filepath (str): Path to the .csv file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    logger.info(f"Loading dataset from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at: {filepath}")
        
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Successfully loaded {len(df)} rows from Deceptive Opinion Spam dataset.")
        return df
    except Exception as e:
        logger.error(f"Error loading Deceptive Opinion dataset: {e}")
        raise
