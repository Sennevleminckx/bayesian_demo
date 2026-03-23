#!/bin/zsh

# ── Go to the script's own directory ─────────────────────────
cd "$(dirname "$0")"

# ── Init conda ───────────────────────────────────────────────
source "$HOME/anaconda3/etc/profile.d/conda.sh"

# ── Create env if it doesn't exist yet ───────────────────────
if ! conda env list | grep -q "^bayesian_demo "; then
    echo "Creating conda environment 'bayesian_demo'..."
    conda create -y -n bayesian_demo python=3.11
    conda activate bayesian_demo
    pip install streamlit scipy plotly numpy
else
    conda activate bayesian_demo
fi

# ── Run the app ───────────────────────────────────────────────
streamlit run bayesian_demo.py
