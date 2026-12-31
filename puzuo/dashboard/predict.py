"""Batch prediction worker for the playground."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def predict(models, requests, *, device=None):
    from ..inference import DecisionModel

    results = []
    for path in models:
        model = DecisionModel(path, device=device)
        results.append(
            {
                "model": str(path),
                "predictions": model.predict_batch(requests),
            }
        )
        del model
    return results


if __name__ == "__main__":
    args = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    with redirect_stdout(sys.stderr):
        result = predict(**args, device=sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
