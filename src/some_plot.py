import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Define per-agent per-setting metrics (mean over episodes)
agents = ["149.171.126.18","149.171.126.16","149.171.126.10","149.171.126.15","149.171.126.14","149.171.126.12","149.171.126.13","149.171.126.11","149.171.126.17","149.171.126.19"]
with_gat = [0.949,0.967,0.960,0.917,0.958,0.947,0.937,0.942,0.970,0.936]
no_gat   = [0.943,0.942,0.935,0.904,0.955,0.895,0.868,0.924,0.963,0.908]

precision_with_gat = [0.820,0.874,0.927,0.837,0.899,0.810,0.782,0.851,0.884,0.770]
precision_no_gat   = [0.814,0.807,0.888,0.829,0.895,0.692,0.627,0.799,0.868,0.732]
recall_with_gat    = [0.992,0.995,0.973,0.995,0.999,0.997,0.994,0.968,0.993,0.998]
recall_no_gat      = [0.975,0.983,0.954,0.975,0.995,0.985,0.991,0.969,0.987,0.964]
accuracy_with_gat  = [0.936,0.956,0.957,0.910,0.952,0.927,0.914,0.933,0.960,0.911]
accuracy_no_gat    = [0.930,0.925,0.932,0.897,0.949,0.861,0.819,0.909,0.952,0.885]
f1_with_gat        = [0.898,0.930,0.949,0.909,0.946,0.894,0.875,0.906,0.935,0.869]
f1_no_gat          = [0.887,0.886,0.920,0.896,0.942,0.813,0.768,0.876,0.924,0.833]
roc_with_gat       = [0.953,0.967,0.960,0.917,0.958,0.947,0.937,0.942,0.970,0.936]
roc_no_gat         = [0.943,0.942,0.935,0.904,0.955,0.895,0.868,0.924,0.963,0.908]

# Create DataFrame
df = pd.DataFrame({
    'Agent': agents,
    'Precision With GAT': precision_with_gat,
    'Precision No GAT': precision_no_gat,
    'Recall With GAT': recall_with_gat,
    'Recall No GAT': recall_no_gat,
    'Accuracy With GAT': accuracy_with_gat,
    'Accuracy No GAT': accuracy_no_gat,
    'F1 With GAT': f1_with_gat,
    'F1 No GAT': f1_no_gat,
    'ROC With GAT': roc_with_gat,
    'ROC No GAT': roc_no_gat
})

# Display table
print("Per-agent metrics (mean over episodes):")
print(df)

# Plot comparison per metric
def plot_metric(metric_name):
    plt.figure(figsize=(10,5))
    x = np.arange(len(agents))
    width = 0.35
    plt.bar(x - width/2, df[f'{metric_name} With GAT'], width, label='Independent + DGI')
    plt.bar(x + width/2, df[f'{metric_name} No GAT'], width, label='Independent')
    plt.xlabel('Agent IP')
    plt.ylabel(metric_name)
    plt.title(f'Per-Agent {metric_name}: Independent vs Indep')
    plt.xticks(x, agents, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{metric_name.lower().replace(" ", "_")}_comparison.png')

for m in ['Precision', 'Recall', 'Accuracy', 'F1', 'ROC']:
    plot_metric(m)

print("Plots saved for each metric comparison per agent.")
