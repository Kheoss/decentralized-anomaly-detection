# src/data_loader.py

from typing import List, Tuple
import pandas as pd
from pathlib import Path
import numpy as np

class DataLoader:
    def __init__(
        self,
        data_dir: str,
        feature_csv_path: str
    ):
        """
        Parameters
        ----------
        data_dir : str
            Path (relative to project root) to the directory containing your headerless CSV flow files.
        feature_csv_path : str
            Path (relative to project root) to the CSV that lists feature names in a "Name" column.
        """
        project_root = Path(__file__).parent.parent.resolve()

        # Resolve and validate paths
        self.data_dir = (project_root / data_dir).resolve()
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        self.feature_csv = (project_root / feature_csv_path).resolve()
        if not self.feature_csv.is_file():
            raise FileNotFoundError(f"Feature CSV file not found: {self.feature_csv}")

        print(f"Loading data from {self.data_dir}")

        # Load feature names and data
        self.feature_names = self.load_feature_names()
        print(f"Loaded {len(self.feature_names)} features from {self.feature_csv.name}")
        self.data_frames = self.load_data()
        print(f"Final data shape: {self.data_frames.shape}")
        self.participants = self.get_participants()
        print(f"Found {len(self.participants)} unique destination IPs")

    def get_participants(self) -> List[str]:
        """
        Returns a list of unique destination IPs from the data.
        Assumes 'dstip' is a column in the data.
        """
        if 'dstip' not in self.data_frames.columns:
            raise KeyError("'dstip' column not found in data")
        return self.data_frames['dstip'].unique().tolist()
    

    def load_feature_names(self) -> List[str]:
        """
        Reads the feature definition CSV and returns a list of feature names.
        Assumes a 'Name' column.
        """
        feats = pd.read_csv(self.feature_csv, encoding='latin1')
        if 'Name' not in feats.columns:
            raise KeyError(f"'Name' column not found in {self.feature_csv}")
        return feats['Name'].tolist()

    def load_data(self) -> pd.DataFrame:
        """
        Loads and merges all headerless CSV files in the data directory.
        Assigns self.feature_names to columns and parses timestamps.
        Returns the concatenated DataFrame.
        """
        csv_files = [file for file in sorted(self.data_dir.glob('*.csv')) if file.name != 'features.csv']
        print(f"Found {len(csv_files)} CSV files in {self.data_dir}")
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        dfs = []
        for csv_path in csv_files:
            df_part = pd.read_csv(
                csv_path,
                header=None,
                names=self.feature_names,
                low_memory=False
            )
            dfs.append(df_part)

        combined = pd.concat(dfs, ignore_index=True)
        print(f"Merged data: {combined.shape[0]} rows, {combined.shape[1]} columns")

        # Convert timestamp columns
        for tcol in ('Stime', 'Ltime'):
            if tcol in combined.columns:
                combined[tcol] = pd.to_datetime(combined[tcol], unit='s')
            else:
                raise KeyError(f"Timestamp column '{tcol}' not found in data")

        return combined

    def get_windowed_vectors(
        self,
        dest_ip: str,
        window_start: pd.Timestamp,
        window_end: pd.Timestamp,
        features: List[str]
    ) -> Tuple[np.ndarray, int]:
        """
        Returns feature matrix X and aggregated label y for flows to dest_ip
        within [window_start, window_end).
        """


        
        # Validate inputs
        if not isinstance(window_start, pd.Timestamp) or not isinstance(window_end, pd.Timestamp):
            raise TypeError("window_start and window_end must be pandas Timestamps")
        if not isinstance(dest_ip, str):
            raise TypeError("dest_ip must be a string")
        if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
            raise TypeError("features must be a list of strings")

        # Filter subset
        subset = self.data_frames[
            (self.data_frames['dstip'] == dest_ip) &
            (self.data_frames['Stime'] >= window_start) &
            (self.data_frames['Stime'] < window_end)
        ]

        if subset.empty:
            return np.zeros((0, len(features))), 0

        X = subset[features].to_numpy()
        y = int((subset['Label'] != 0).any())
        return X, y
