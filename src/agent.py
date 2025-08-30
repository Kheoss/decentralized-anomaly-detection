import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer

class Agent:
    """
    Represents one destination-IP "agent" in the MARL+GAT system.
    Encapsulates:
      - Its IP address
      - Reference to the shared NB15DataLoader
      - Reference to a FeatureEngineer
      - State for previous summary (for delta features)
      - History of steps (for training/evaluation)
    """
    def __init__(
        self,
        ip: str,
        loader: DataLoader,
        fe: FeatureEngineer
    ):
        self.ip = ip
        self.loader = loader
        self.fe = fe
        self.prev_summary: Optional[pd.Series] = None
        # history entries: Dict with keys 'window_start','window_end','features','action','reward'
        self.history: list[Dict[str, Any]] = []

    def compute_summary(
        self,
        window_start: datetime,
        window_end: datetime
    ) -> pd.Series:
        """
        Fetch flows for this agent's IP in the given time window,
        compute feature summary via FeatureEngineer, and update prev_summary.
        Returns the summary vector as a pandas Series.
        """
        # Filter raw flows for this IP and window
        df = self.loader.data_frames
        flows = df[
            (df['dstip'] == self.ip) &
            (df['Stime'] >= window_start) &
            (df['Stime'] < window_end)
        ]
        # Compute summary
        summary = self.fe.aggregate(flows, prev_summary=self.prev_summary)
        # Annotate metadata
        summary['dstip'] = self.ip
        summary['window_start'] = window_start
        summary['window_end'] = window_end
        # Update state for next delta calc
        self.prev_summary = summary.drop(labels=['dstip','window_start','window_end'])
        return summary

    def record_step(
        self,
        summary: pd.Series,
        action: int,
        reward: float
    ) -> None:
        """
        Record a step for this agent: the summary, chosen action, and obtained reward.
        """
        self.history.append({
            'window_start': summary['window_start'],
            'window_end': summary['window_end'],
            'features': summary.drop(labels=['dstip','window_start','window_end']).to_dict(),
            'action': action,
            'reward': reward
        })

    def reset(self) -> None:
        """
        Clear history and previous summary before a new episode.
        """
        self.prev_summary = None
        self.history.clear()
