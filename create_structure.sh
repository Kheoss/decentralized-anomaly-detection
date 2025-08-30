#!/usr/bin/env bash
set -euo pipefail

# Root-level files
touch requirements.txt README.md

# Create directories
mkdir -p data src notebooks

# Populate data/
touch data/file1.csv data/file2.csv

# Populate src/ with stubs
cat > src/data_loader.py << 'EOF'
# ► loads & merges CSVs
EOF

cat > src/feature_engineering.py << 'EOF'
# ► aggregates flows into windowed vectors
EOF

cat > src/graph_builder.py << 'EOF'
# ► builds adjacency (edges) among IP “agents”
EOF

cat > src/env.py << 'EOF'
# ► MultiAgentEnv wrapper for MARL
EOF

cat > src/gat_model.py << 'EOF'
# ► GAT definition & training utilities
EOF

cat > src/marl_trainer.py << 'EOF'
# ► QMIX/VDN setup & training loop
EOF

cat > src/inference.py << 'EOF'
# ► loading trained nets and making decisions
EOF

# Create notebooks/
touch notebooks/EDA.ipynb

echo "Project hierarchy created!"
