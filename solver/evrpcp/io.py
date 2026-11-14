from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_instance(path: str | Path) -> dict[str, Any]:
    instance_path = Path(path).resolve()
    instance = json.loads(instance_path.read_text(encoding="utf-8"))
    instance["_source_path"] = str(instance_path)
    return instance


def node_map(instance: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        node["id"]: node
        for group in instance["nodes"].values()
        for node in group
    }


def lsp_ids(instance: dict[str, Any]) -> list[str]:
    return sorted({node["lsp"] for node in instance["nodes"]["depots"]})

