import json
from pathlib import Path
from fastapi import APIRouter

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

DATASET_PATH = Path(__file__).parent.parent.parent.parent / "evaluation" / "dataset.json"

@router.get("/dataset")
def get_evaluation_dataset():
    """Return the official evaluation benchmark dataset."""
    if DATASET_PATH.exists():
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {"dataset": data, "total": len(data)}
    return {"dataset": [], "total": 0}
