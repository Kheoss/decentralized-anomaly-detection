# src/feature_engineering.py

import pandas as pd
import numpy as np
from typing import List, Optional
from scipy.stats import entropy

class FeatureEngineer:
    """
    Aggregates raw NB-15 flows into fixed-length summary vectors per window.
    Computes volume, network-stack, timing, protocol/service, deep-flow,
    ratio, and optional temporal delta features.
    """
    def __init__(
        self,
        numeric_features: List[str],
        network_stack_features: List[str],
        categorical_features: List[str],
        deep_flow_features: List[str],
        window_seconds: int = 3
    ):
        self.numeric_features = numeric_features
        self.network_stack_features = network_stack_features
        self.categorical_features = categorical_features
        self.deep_flow_features = deep_flow_features
        self.window_seconds = window_seconds

    def _compute_entropy(self, series: pd.Series) -> float:
        probs = series.value_counts(normalize=True)
        return float(entropy(probs + 1e-9, base=2))

    def aggregate(
        self,
        flows: pd.DataFrame,
        prev_summary: Optional[pd.Series] = None
    ) -> pd.Series:
        """
        Aggregate flows within a window to feature vector.
        If prev_summary provided, also computes delta features.
        """
        # Work on a copy to avoid SettingWithCopy issues when converting dtypes
        flows = flows.copy()
        out = {}

        # Ensure numeric columns are numeric dtype
        for col in self.numeric_features + self.network_stack_features + self.deep_flow_features:
            if col in flows.columns:
                flows[col] = pd.to_numeric(flows[col], errors='coerce')

        # 1. Volume & Rate
        count = len(flows)
        out['flow_count'] = count
        out['flows_per_sec'] = float(count / self.window_seconds) if count else 0.0

        # 2. Numeric features: mean & std
        for f in self.numeric_features:
            vals = flows[f].dropna() if f in flows else pd.Series(dtype=float)
            out[f + '_mean'] = float(vals.mean()) if len(vals) else 0.0
            out[f + '_std']  = float(vals.std())  if len(vals) else 0.0

        # 3. Network-stack signals: mean & std for TTL, loss, window size
        for f in self.network_stack_features:
            vals = flows[f].dropna() if f in flows else pd.Series(dtype=float)
            out[f + '_mean'] = float(vals.mean()) if len(vals) else 0.0
            out[f + '_std']  = float(vals.std())  if len(vals) else 0.0

        # 4. Protocol/Service: unique count & entropy
        for cat in self.categorical_features:
            if cat in flows:
                out[f'{cat}_unique']  = int(flows[cat].nunique())
                out[f'{cat}_entropy'] = self._compute_entropy(flows[cat])
            else:
                out[f'{cat}_unique'] = 0
                out[f'{cat}_entropy'] = 0.0

        # 5. Deep-flow indicators: mean & std
        for f in self.deep_flow_features:
            vals = flows[f].dropna() if f in flows else pd.Series(dtype=float)
            out[f + '_mean'] = float(vals.mean()) if len(vals) else 0.0
            out[f + '_std']  = float(vals.std())  if len(vals) else 0.0

        # 6. Ratios & derived metrics
        sbytes = flows.get('sbytes', pd.Series(dtype=float)).sum()
        dbytes = flows.get('dbytes', pd.Series(dtype=float)).sum()
        out['ratio_s2d'] = float(sbytes / dbytes) if dbytes else 0.0
        out['ratio_d2s'] = float(dbytes / sbytes) if sbytes else 0.0
        total_bytes = sbytes + dbytes
        total_pkts = flows.get('Spkts', pd.Series(dtype=float)).sum() + flows.get('Dpkts', pd.Series(dtype=float)).sum()
        dur_sum = flows.get('dur', pd.Series(dtype=float)).sum()
        sloss_sum = flows.get('sloss', pd.Series(dtype=float)).sum()
        dloss_sum = flows.get('dloss', pd.Series(dtype=float)).sum()
        out['dur_per_byte'] = float(dur_sum / total_bytes) if total_bytes else 0.0
        out['retrans_rate'] = float((sloss_sum + dloss_sum) / total_pkts) if total_pkts else 0.0

        # 7. Temporal dynamics: delta from previous summary
        if prev_summary is not None:
            for k, v in list(out.items()):
                prev_val = prev_summary.get(k, 0.0)
                out[f'{k}_delta'] = v - prev_val

        return pd.Series(out)
