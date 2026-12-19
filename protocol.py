"""Settings for the CATHACTION human training subset only."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / 'protocol.json').read_text())
ARCHIVE = ROOT / 'data/raw/segmentation_human_train.zip'

def update(p, add, delete):
    return p + (1 - p) * add - p * delete
