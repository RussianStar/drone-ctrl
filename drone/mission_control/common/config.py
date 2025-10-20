"""Configuration loader with graceful fallbacks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    yaml = None


@dataclass
class MissionConfig:
    mission: Dict[str, Any] = field(default_factory=dict)
    links: Dict[str, Any] = field(default_factory=dict)
    controllers: Dict[str, Any] = field(default_factory=dict)
    perception: Dict[str, Any] = field(default_factory=dict)
    logging: Dict[str, Any] = field(default_factory=dict)

    @property
    def default_mode(self) -> str:
        mission_section = self.mission or {}
        return str(mission_section.get("default_mode", "hover"))

    @property
    def optical_flow(self) -> Dict[str, Any]:
        return dict(self.perception.get("optical_flow", {}))

    @classmethod
    def from_file(cls, path: Path) -> "MissionConfig":
        if not path.exists():
            raise FileNotFoundError(path)

        text = path.read_text(encoding="utf-8")
        data = cls._parse(text)
        keys = ("mission", "links", "controllers", "perception", "logging")
        return cls(**{k: data.get(k, {}) for k in keys})

    @staticmethod
    def _parse(text: str) -> Dict[str, Any]:
        if yaml is not None:
            return dict(yaml.safe_load(text) or {})

        # Very small YAML subset parser: supports comments and simple dicts.
        result: Dict[str, Any] = {}
        stack: list[Dict[str, Any]] = [result]
        indent_stack: list[int] = [0]

        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line:
                continue

            stripped = line.lstrip()
            indent = len(line) - len(stripped)

            # Adjust stack based on indentation
            while indent < indent_stack[-1] and len(stack) > 1:
                stack.pop()
                indent_stack.pop()

            current = stack[-1]

            if stripped.endswith(":"):
                key = stripped[:-1]
                current[key] = {}
                stack.append(current[key])
                indent_stack.append(indent + 2)
                continue

            if ":" not in stripped:
                continue

            key, value = [part.strip() for part in stripped.split(":", 1)]
            if value.startswith("[") and value.endswith("]"):
                current[key] = json.loads(value.replace("'", '"'))
            elif value.lower() in {"true", "false"}:
                current[key] = value.lower() == "true"
            else:
                try:
                    current[key] = float(value)
                except ValueError:
                    current[key] = value

        return result
