from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import psutil

from algorithms.apriori import mine_apriori
from algorithms.fp_growth import mine_fp_growth
from algorithms.pcy import mine_pcy_pairs
from configs.settings import AppSettings
from pipeline.synthetic import make_synthetic_baskets


@dataclass
class BenchRow:
    algorithm: str
    n_transactions: int
    wall_time_sec: float
    rss_delta_mb: float
    notes: str = ""


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024**2)


def _time_run(fn: Callable[[], None]) -> tuple[float, float]:
    gc.collect()
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    fn()
    wall = time.perf_counter() - t0
    rss_after = _rss_mb()
    return wall, max(0.0, rss_after - rss_before)


def run_benchmark_suite(
    settings: AppSettings,
    output_path: Path | None = None,
) -> list[BenchRow]:
    """
    Compare Apriori, PCY, FP-Growth on synthetic data at increasing scales.
    Optionally Spark (local) when mining.enable_spark and pyspark installed.
    """
    rows: list[BenchRow] = []
    print("Benchmark suite: synthetic baskets, comparing algorithms.", flush=True)
    ms = settings.mining.min_support
    buckets = settings.mining.pcy_bucket_count
    # Pair mining dominates runtime comparisons; k=3 makes Apriori/FP candidate scans prohibitive on large n.
    max_k = min(2, settings.mining.max_itemset_size)
    bench = settings.benchmark

    for n in bench.sample_sizes:
        txs = make_synthetic_baskets(
            n_transactions=n,
            n_items=min(1200, max(200, n // 15)),
            avg_basket_size=8,
            seed=settings.pipeline.random_seed,
        )
        baskets_list = [sorted(t) for t in txs]
        # Raise support with n so candidate pair counts stay tractable for fair timing.
        ms_n = max(ms, max(8, n // 25))

        def run_apriori() -> None:
            mine_apriori(txs, ms_n, max_itemset_size=max_k)

        def run_pcy() -> None:
            mine_pcy_pairs(txs, ms_n, buckets)

        def run_fp() -> None:
            mine_fp_growth(txs, ms_n, max_itemset_size=max_k)

        for name, fn in (
            ("apriori", run_apriori),
            ("pcy_pairs", run_pcy),
            ("fp_growth", run_fp),
        ):
            print(f"  {name}  n={n} ...", flush=True)
            # Warmup
            for _ in range(bench.warmup_runs):
                fn()
            times: list[float] = []
            rss_deltas: list[float] = []
            for _ in range(bench.timed_runs):
                w, d = _time_run(fn)
                times.append(w)
                rss_deltas.append(d)
            rows.append(
                BenchRow(
                    algorithm=name,
                    n_transactions=n,
                    wall_time_sec=sum(times) / len(times),
                    rss_delta_mb=sum(rss_deltas) / len(rss_deltas),
                    notes="mean over timed_runs; rss delta is rough process RSS",
                )
            )

        if bench.enable_spark:
            from algorithms.spark_mining import (
                create_local_spark,
                mine_apriori_pairs_spark,
                mine_pcy_pairs_spark,
                spark_available,
            )

            if spark_available():
                spark = create_local_spark()

                def run_spark_ap() -> None:
                    mine_apriori_pairs_spark(baskets_list, ms_n, spark)

                def run_spark_pcy() -> None:
                    mine_pcy_pairs_spark(baskets_list, ms_n, buckets, spark)

                for name, fn in (
                    ("spark_apriori_pairs", run_spark_ap),
                    ("spark_pcy_pairs", run_spark_pcy),
                ):
                    for _ in range(bench.warmup_runs):
                        fn()
                    times = []
                    rss_deltas = []
                    for _ in range(bench.timed_runs):
                        w, d = _time_run(fn)
                        times.append(w)
                        rss_deltas.append(d)
                    rows.append(
                        BenchRow(
                            algorithm=name,
                            n_transactions=n,
                            wall_time_sec=sum(times) / len(times),
                            rss_delta_mb=sum(rss_deltas) / len(rss_deltas),
                            notes="PySpark local[*]; JVM memory not fully captured by RSS",
                        )
                    )
                spark.stop()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, Any]] = [asdict(r) for r in rows]
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return rows
