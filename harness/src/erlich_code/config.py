"""The settings kept between sessions: for now, the default model."""

import json
import os
from pathlib import Path

from erlich_code.picker import MODEL_ID


def load_default_model(path):
    """The saved default model ID, or None if there is none or it is unusable."""
    try:
        model = json.loads(Path(path).read_text(encoding="utf-8"))["default_model"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(model, str) and MODEL_ID.fullmatch(model):
        return model
    return None


def save_default_model(path, model):
    """Keep the model as the default for next sessions. Raises OSError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"default_model": model}), encoding="utf-8")
    os.replace(temporary, path)
