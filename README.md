# Decentralized Learning Towards Passport-Grade Anomaly Detection

This repository contains the implementation and experimental setup for the thesis:  
**“Decentralized Learning Towards Passport-Grade Anomaly Detection”**  
by _Vlad-Mihai Constantinescu_ (TU Delft, 2025).  
📄 [Full Thesis PDF](https://repository.tudelft.nl/record/uuid:9e132584-507a-4954-a48a-5d22fb55c976)

---

## 🚀 Overview

Traditional SIEM (Security Information and Event Management) systems centralize logs for analysis, which introduces:

- Bandwidth and storage bottlenecks
- Privacy and GDPR compliance challenges
- Single points of failure

This project proposes a **fully decentralized anomaly detection framework** tailored for federated environments such as the **European Blockchain Services Infrastructure (EBSI)**.

The system combines:

- **Deep Graph Infomax (DGI)** for self-supervised subnet graph embeddings
- **LSTM-augmented PPO agents** for temporal anomaly detection
- **Privacy-preserving collaboration** between agents via aggregated anomaly signals

## Dataset in use: UNSW-NB15, to be added in /data folder.

## 📂 Repository Structure

```
├── figures/ # Figures/charts/plots resulted from this work's analysis
├── ray_results/independent_lstm_ppo/ # Training results & logs from RL experiments
├── src/ # Core source code (agents, graph models, training loops)
├── create_structure.sh # Script to bootstrap project directories
├── dgi_encoder.pt # Pretrained Deep Graph Infomax encoder checkpoint
├── gat_central_best.pt # Pretrained GAT model checkpoint
├── README.md # Project documentation
├── requirements.txt # Python dependencies
└── setup.py # Packaging / install script
```

## ⚙️ Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/kheoss/decentralized-anomaly-detection.git
   cd decentralized-anomaly-detection
   ```

2. Create and activate a virtual environment (optional but recommended):

```bash
python3 -m venv venv
source venv/bin/activate # Linux/macOS
venv\Scripts\activate # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### 📊 Dataset

This work uses the UNSW-NB15 dataset
, which provides network flow records.

Flows are aggregated into 3-second windows

Subnet graphs are constructed on /24 IP blocks

Features include traffic volume, behavior flags, counters, and timestamps

A preprocessing script is provided in data/preprocess_unsw.py to merge raw CSVs into a unified dataset.

### 🏗️ Methodology

The pipeline consists of four stages:

Local Feature Aggregation – Nodes aggregate raw flow records into time windows.

Subnet Graph Construction – Build /24 subnet adjacency graphs.

Graph Embedding (DGI) – Learn dynamic embeddings with self-supervised contrastive learning.

Multi-Agent Reinforcement Learning – Independent PPO-LSTM agents decide on anomaly alerts using both raw features and embeddings.

Agents exchange only low-dimensional embeddings and binary alerts via a gossip protocol, preserving privacy.

### 📈 Key Results

Improved ROC-AUC from ~0.936 → ~0.95

Improved F1-score from ~0.89 → ~0.913

System scales efficiently up to 125+ agents with sub-second latency

### 🔒 Threat Model

No raw logs are shared between nodes

Adversaries can launch targeted or distributed attacks, but cannot tamper with detection logic

Agents remain resilient under partial network failures

### 📌 Future Work

Adaptive graph topologies (dynamic subnet structures)

Cold-start handling for new agents

Hierarchical clustering for very large networks

Meta-learning for faster per-agent adaptation

### 📚 Citation

If you use this code in your research, please cite:

```
@mastersthesis{constantinescu2025decentralized,
title={Decentralized Learning Towards Passport-Grade Anomaly Detection},
author={Constantinescu, Vlad-Mihai},
school={Delft University of Technology},
year={2025}
}

```
