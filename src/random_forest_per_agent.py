#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score
import joblib

from src.data_loader import DataLoader

# Paths
data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
feature_csv = os.path.join(data_dir, 'features.csv')
summary_path = os.path.join(data_dir, 'summary_3s.parquet')

# Load & preprocess
data_loader = DataLoader(data_dir=data_dir, feature_csv_path=feature_csv)
df = data_loader.data_frames.copy()
df['window_start'] = df['Stime'].dt.floor('3s')
labels_df = df.groupby(['dstip', 'window_start'])['Label'].max().reset_index()
summary = pd.read_parquet(summary_path)
summary = summary.merge(labels_df, on=['dstip', 'window_start'], how='left').fillna(0)
summary['Label'] = summary['Label'].astype(int)

# Select first N IPs and feature columns
NUM_IPS = 47
participants = data_loader.participants[:NUM_IPS]
feature_cols = [c for c in summary.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]

print(f"Using {NUM_IPS} IPs: {participants}")
# Build time-series arrays
windows = sorted(summary['window_start'].unique())
T = len(windows)
F = len(feature_cols)
print(f"Total windows: {T}, Features per IP: {F}")
data = np.zeros((T, NUM_IPS, F), dtype=np.float32)
labels = np.zeros((T, NUM_IPS), dtype=int)

for t, ws in enumerate(windows):
    grp = summary[summary['window_start'] == ws]
    for i, ip in enumerate(participants):
        row = grp[grp['dstip'] == ip]
        if not row.empty:
            data[t, i] = row[feature_cols].iloc[0].to_numpy(dtype=np.float32)
            labels[t, i] = int(row['Label'].iloc[0])

# Train independent classifier per IP
models = {}

for i in range(NUM_IPS):
    ip = participants[i]
    print(f"\nTraining classifier for IP {i}: {ip}")

    # Extract features and labels for this IP
    Xi = data[:, i, :]            # shape (T, F)
    yi = labels[:, i]             # shape (T,)

    # Train/test split (stratify on yi if possible)
    stratify = yi if len(np.unique(yi)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        Xi, yi, test_size=0.2, random_state=42, stratify=stratify
    )

    # Fit Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=0,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # Save model
    model_path = os.path.join(data_dir, f'rf_model_ip_{i}.joblib')
    joblib.dump(rf, model_path)
    models[ip] = rf

    # Evaluate
    y_pred = rf.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=1):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")

print("\nAll per-IP classifiers trained and saved to data directory.")
