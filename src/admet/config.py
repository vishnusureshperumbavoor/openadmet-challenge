"""Config loading with light, readable attribute access."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config:
    """Thin wrapper over the YAML tree.

    ``cfg["data.columns"]["PPB_fu"]`` and ``cfg.data.columns`` both work.
    """

    def __init__(self, tree: dict[str, Any], path: Path | None = None):
        self._tree = tree
        self.path = path

    def __getitem__(self, key: str) -> Any:
        value = self._tree[key]
        return Config(value, self.path) if isinstance(value, dict) else value

    def get(self, key: str, default: Any = None) -> Any:
        value = self._tree.get(key, default)
        return Config(value, self.path) if isinstance(value, dict) else value

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"Missing config key: {key}") from exc

    def as_dict(self) -> dict[str, Any]:
        return self._tree

    def resolve(self, *keys: str) -> Path:
        """Resolve a config value (given by its key path) to an absolute Path.

        Relative values are anchored at the project root (the parent of configs/).
        """
        node: Any = self._tree
        for key in keys:
            node = node[key]
        p = Path(str(node))
        root = self.path.parent.parent if self.path else Path.cwd()
        return p if p.is_absolute() else root / p


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as fh:
        tree = yaml.safe_load(fh) or {}
    return Config(tree, path)
