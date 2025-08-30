import numpy as np
import pandas as pd
from src.data_loader import DataLoader
import os

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
FEATURE_CSV = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')

# Load raw df and summary merge
loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
df = loader.data_frames.copy()
df['window_start'] = df['Stime'].dt.floor('3s')
grp = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
summary = pd.read_parquet(SUMMARY_PATH)
summary = summary.merge(grp, on=['dstip','window_start'], how='left').fillna(0)

# Participants & features
NUM_IPS = 47
parts = loader.participants[:NUM_IPS]
feat_cols = [c for c in summary.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]

# Compute stats
windows = sorted(summary['window_start'].unique())
T = len(windows)
F = len(feat_cols)

assert pd.api.types.is_datetime64_any_dtype(df['Stime']), "Stime must be datetime"
print(f"Raw rows: {len(df)}, unique windows: {T}, features per IP: {F}")

# Build arrays
data = np.zeros((T, NUM_IPS, F), dtype=np.float32)
labels = np.zeros((T, NUM_IPS), dtype=int)
for t, ws in enumerate(windows):
    grp_t = summary[summary['window_start']==ws]
    for i, ip in enumerate(parts):
        row = grp_t[grp_t['dstip']==ip]
        if not row.empty:
            data[t, i] = row[feat_cols].iloc[0].to_numpy(dtype=np.float32)
            labels[t, i] = int(row['Label'].iloc[0])

# Post-build checks
nonzero = (data.reshape(T*NUM_IPS, -1).sum(axis=1)!=0).sum()
positive_labels = labels.sum()
print(f"Non-zero feature rows: {nonzero}/{T*NUM_IPS}")
print(f"Total positive labels: {positive_labels}")
assert nonzero > 0, "No features loaded!"
assert positive_labels > 0, "No positive labels!"

print("Data integrity checks passed.")