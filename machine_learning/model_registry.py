from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib


class ModelRegistry:
    def __init__(self, root="data/ml_models"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_metadata(self, name, metadata):
        path = self.root / f"{name}.json"
        payload = {
            "name": name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            **metadata,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save(self, name, model, metadata=None):
        if not name or Path(name).name != name:
            raise ValueError("Model name must be a simple registry filename stem.")
        model_path = self.root / f"{name}.joblib"
        joblib.dump(model, model_path)
        metadata_path = self.save_metadata(name, metadata or {})
        return {"name": name, "model_path": model_path, "metadata_path": metadata_path}

    save_model = save

    def load(self, name):
        return joblib.load(self.root / f"{name}.joblib")

    load_model = load

    def metadata(self, name):
        return json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))

    def _state(self):
        if not (self.root / "registry.json").exists():
            return {"active": {}, "history": {}}
        return json.loads((self.root / "registry.json").read_text(encoding="utf-8"))

    def _write_state(self, state):
        (self.root / "registry.json").write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def promote(self, name, *, allow_synthetic=False):
        metadata = self.metadata(name)
        sources = set(metadata.get("label_sources", []))
        if metadata.get("synthetic_only") or (sources == {"synthetic"} and not allow_synthetic):
            raise ValueError("Synthetic-only models cannot be promoted as production models.")
        if not sources or sources == {"synthetic"}:
            raise ValueError("Promotion requires recorded human or human_feedback labels.")
        if not (self.root / f"{name}.joblib").exists():
            raise FileNotFoundError(name)
        state = self._state()
        previous = state["active"].get("relevance")
        state["history"].setdefault("relevance", [])
        if previous and previous != name:
            state["history"]["relevance"].append(previous)
        state["active"]["relevance"] = name
        self._write_state(state)
        return name

    def active(self, task="relevance"):
        return self._state()["active"].get(task)

    def get_active(self, task="relevance"):
        name = self.active(task)
        return None if name is None else self.load(name)

    def rollback(self, name=None, task="relevance"):
        state = self._state()
        current = state["active"].get(task)
        if name is None:
            history = state["history"].get(task, [])
            if not history:
                raise ValueError("No previous model is available for rollback.")
            name = history.pop()
        if not (self.root / f"{name}.joblib").exists():
            raise FileNotFoundError(name)
        if current and current != name:
            state["history"].setdefault(task, []).append(current)
        state["active"][task] = name
        self._write_state(state)
        return name

    def list_models(self):
        return sorted(path.stem for path in self.root.glob("*.joblib"))
