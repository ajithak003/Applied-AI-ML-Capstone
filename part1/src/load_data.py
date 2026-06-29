from pathlib import Path
from typing import Union

import pandas as pd


def load_data(path: Union[str, Path]) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    print(f"Loaded dataset from {path} with shape {df.shape}")
    return df
