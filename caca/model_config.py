"""Optional immutable Hugging Face revision manifest for reproducible loading."""
import json
import os
import re
from pathlib import Path

def revision_kwargs(model_id: str) -> dict:
    path=os.getenv("CACA_MODEL_REVISIONS")
    if not path:
        return {}
    mapping=json.loads(Path(path).read_text(encoding="utf-8"))
    revision=mapping.get(model_id)
    if not isinstance(revision,str) or not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise ValueError(f"No immutable revision recorded for {model_id}")
    return {"revision":revision}
