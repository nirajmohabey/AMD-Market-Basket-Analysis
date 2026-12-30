from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathsConfig(BaseModel):
    actors_csv: str = "data/raw/actors.csv"
    output_dir: str = "outputs"


class PipelineConfig(BaseModel):
    sample_fraction: float = 1.0
    random_seed: int = 42
    min_basket_size: int = 2


class SyntheticConfig(BaseModel):
    n_transactions: int = 8_000
    n_items: int = 400
    avg_basket_size: int = 10
    planted_groups: list[list[int]] = Field(default_factory=list)
    group_rate: float = Field(default=0.02, gt=0, le=1)


class MiningConfig(BaseModel):
    min_support: int = 10
    """If set, overrides min_support with max(1, int(fraction * n_transactions))."""
    min_support_fraction: float | None = None
    max_itemset_size: int = 3
    pcy_bucket_count: int = 1000019


class RecommendationConfig(BaseModel):
    min_confidence: float = 0.08
    top_k: int = 15


class BenchmarkConfig(BaseModel):
    sample_sizes: list[int] = Field(default_factory=lambda: [1500, 5000, 12000])
    warmup_runs: int = 0
    timed_runs: int = 1
    enable_spark: bool = False


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MBA_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    mining: MiningConfig = Field(default_factory=MiningConfig)
    recommendation: RecommendationConfig = Field(default_factory=RecommendationConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)

    @classmethod
    def from_yaml_dict(cls, data: dict[str, Any]) -> AppSettings:
        return cls(
            paths=PathsConfig(**data.get("paths", {})),
            pipeline=PipelineConfig(**data.get("pipeline", {})),
            synthetic=SyntheticConfig(**data.get("synthetic", {})),
            mining=MiningConfig(**data.get("mining", {})),
            recommendation=RecommendationConfig(**data.get("recommendation", {})),
            benchmark=BenchmarkConfig(**data.get("benchmark", {})),
        )


def load_settings(config_path: Path | str | None = None) -> AppSettings:
    root = Path(__file__).resolve().parent.parent
    path = Path(config_path) if config_path else root / "configs" / "default.yaml"
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return AppSettings.from_yaml_dict(data)
    return AppSettings()
