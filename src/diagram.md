```mermaid
flowchart TD
  subgraph Agent_i["Agent i"]
    AF_i["Raw Flows → 3s Window Aggregator → x_i"]
    AG_i["Combine x_i & z_i → o_i"]
    P_i["Policy_i (LSTM-PPO)\nLSTM → MLP → π(a│o), V(o)"]
  end

  subgraph Agent_j["Agent j"]
    AF_j["Raw Flows → 3s Window Aggregator → x_j"]
    AG_j["Combine x_j & z_j → o_j"]
    P_j["Policy_j (LSTM-PPO)\nLSTM → MLP → π(a│o), V(o)"]
  end

  subgraph DGI_Encoder["DGI Encoder (shared)"]
    D1["GATConv1 → ELU → Dropout"]
    D2["GATConv2"]
    D3["Summary & Contrastive Fine-tune"]
  end

  %% Data flow into DGI encoder
  AF_i -->|x_i| DGI_Encoder
  AF_j -->|x_j| DGI_Encoder

  %% Encoder outputs embeddings back to agents
  DGI_Encoder -->|z_i| AG_i
  DGI_Encoder -->|z_j| AG_j

  %% Agents feed observations into their own policies
  AG_i -->|o_i| P_i
  AG_j -->|o_j| P_j

  %% Policies output actions back to agents
  P_i -->|a_i| Agent_i
  P_j -->|a_j| Agent_j

  %% Inter-agent alert sharing
  P_i -- "share alert a_i" --> P_j
  P_j -- "share alert a_j" --> P_i

  %% Styling
  style Agent_i    fill:#f9f,stroke:#333,stroke-width:2px
  style Agent_j    fill:#f9f,stroke:#333,stroke-width:2px
  style DGI_Encoder fill:#9ff,stroke:#333,stroke-width:2px
  style P_i        fill:#ff9,stroke:#333,stroke-width:2px
  style P_j        fill:#ff9,stroke:#333,stroke-width:2px


```
