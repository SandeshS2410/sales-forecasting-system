"""
train.py
────────
Entry point: run this once to train all models and save outputs.
Usage:
    python train.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.model_selector import ModelSelector

if __name__ == "__main__":
    selector = ModelSelector()
    selector.train()
    print("\n✓ Training complete. Start the API with:  python api/app.py")
