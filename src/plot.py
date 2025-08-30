import pandas as pd
import matplotlib.pyplot as plt

# System-wide metrics per episode for three policies
data = [
    # Independent (No GAT)
    {"Setting": "Independent", "Episode": 1, "Precision": 0.793, "Recall": 0.977, "Accuracy": 0.906, "F1": 0.876, "ROC": 0.923},
    {"Setting": "Independent", "Episode": 2, "Precision": 0.820, "Recall": 0.971, "Accuracy": 0.918, "F1": 0.889, "ROC": 0.931},
    {"Setting": "Independent", "Episode": 3, "Precision": 0.827, "Recall": 0.976, "Accuracy": 0.923, "F1": 0.895, "ROC": 0.936},
    # With GAT
    {"Setting": "With GAT",  "Episode": 1, "Precision": 0.847, "Recall": 0.990, "Accuracy": 0.936, "F1": 0.913, "ROC": 0.949},
    {"Setting": "With GAT",  "Episode": 2, "Precision": 0.845, "Recall": 0.984, "Accuracy": 0.933, "F1": 0.909, "ROC": 0.946},
    {"Setting": "With GAT",  "Episode": 3, "Precision": 0.846, "Recall": 0.986, "Accuracy": 0.935, "F1": 0.911, "ROC": 0.947},
    # Shared PPO
    {"Setting": "Shared PPO", "Episode": 1, "Precision": 0.849, "Recall": 0.977, "Accuracy": 0.933, "F1": 0.909, "ROC": 0.944},
    {"Setting": "Shared PPO", "Episode": 2, "Precision": 0.846, "Recall": 0.988, "Accuracy": 0.935, "F1": 0.912, "ROC": 0.948},
    {"Setting": "Shared PPO", "Episode": 3, "Precision": 0.846, "Recall": 0.994, "Accuracy": 0.936, "F1": 0.914, "ROC": 0.950},
]

# Create DataFrame
df = pd.DataFrame(data)

# Display pivot table
print("System-wide metrics table:")
print(df.pivot(index="Episode", columns="Setting", values=["Precision","Recall","Accuracy","F1","ROC"]))

# Plot each metric vs episode
metrics = ["Precision", "Recall", "Accuracy", "F1", "ROC"]
for metric in metrics:
    plt.figure()
    for setting in df['Setting'].unique():
        sub = df[df['Setting'] == setting]
        plt.plot(sub['Episode'], sub[metric], marker='o', label=setting)
    plt.xlabel('Episode')
    plt.ylabel(metric)
    plt.title(f'{metric} per Episode: System-Wide Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'system_{metric.lower()}_comparison.png')
    plt.close()

print("Plots saved: system_<metric>_comparison.png")
