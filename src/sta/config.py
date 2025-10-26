"""Load YAML configs for benchmark runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class RunConfig:
    audio_dir: Path
    output_dir: Path = Path("outputs")
    codecs: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    device: str = "cpu"
    max_seconds: float | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        data = yaml.safe_load(Path(path).read_text())
        return cls(
            audio_dir=Path(data["audio_dir"]),
            output_dir=Path(data.get("output_dir", "outputs")),
            codecs=list(data.get("codecs", [])),
            metrics=list(data.get("metrics", [])),
            device=data.get("device", "cpu"),
            max_seconds=data.get("max_seconds"),
        )
