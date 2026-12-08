"""Display the original independent text-only design review (offline)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    review = json.loads((HERE / "results" / "design_review.json").read_text())
    print(review["model"], review["created_at"], review["response"], sep="\n\n")
