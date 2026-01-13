SafeLink Phishing Detector

Overview
- Small project that extracts URL features and trains multiple models (classical + neural nets). Includes a Colab-friendly interactive UI and local fallbacks.

Quick start (local)
1. Create a virtualenv and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the interactive UI (console-friendly fallback):

```bash
python hear_animi/main.py
```

Notes
- The project supports running in Google Colab for interactive JS callbacks. When not in Colab the code uses console fallbacks and saves reports/datasets locally.
- If you plan to deploy on GitHub Pages or similar, remove Colab-specific UI sections and serve a web UI instead.
