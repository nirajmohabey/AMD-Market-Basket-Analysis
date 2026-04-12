"""
Optional PySpark implementations for scalability experiments (local[*]).
Uses the same deterministic pair_bucket as standalone PCY.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from algorithms.hashing import pair_bucket

try:
    import pyspark
    from pyspark.sql import SparkSession

    _HAS_SPARK = True
except ImportError:
    _HAS_SPARK = False
    pyspark = None  # type: ignore[assignment]
    SparkSession = None  # type: ignore[assignment,misc]


def spark_available() -> bool:
    return _HAS_SPARK


def mine_apriori_pairs_spark(
    baskets: Sequence[list[int]],
    min_support: int,
    spark: SparkSession,
) -> tuple[dict[int, int], dict[frozenset[int], int]]:
    """Two-pass Apriori for pairs only; returns singleton and pair counts."""
    sc = spark.sparkContext
    rdd = sc.parallelize([list(b) for b in baskets])

    singles = (
        rdd.flatMap(lambda basket: [(item, 1) for item in basket])
        .reduceByKey(lambda a, b: a + b)
        .filter(lambda x: x[1] >= min_support)
        .cache()
    )
    freq_map = singles.collectAsMap()

    def filter_basket(basket: list[int]) -> list[int]:
        return [x for x in basket if x in freq_map]

    pairs = (
        rdd.map(filter_basket)
        .flatMap(
            lambda basket: [
                (frozenset((a, b)), 1) for a, b in combinations(sorted(basket), 2)
            ]
        )
        .reduceByKey(lambda a, b: a + b)
        .filter(lambda x: x[1] >= min_support)
    )
    pair_map = dict(pairs.collect())
    return dict(freq_map), pair_map


def mine_pcy_pairs_spark(
    baskets: Sequence[list[int]],
    min_support: int,
    num_buckets: int,
    spark: SparkSession,
) -> tuple[dict[int, int], dict[frozenset[int], int]]:
    """PCY pairs: distributed bucket counts + second pass with bitmap."""
    import numpy as np

    sc = spark.sparkContext
    rdd = sc.parallelize([list(b) for b in baskets])

    singles = (
        rdd.flatMap(lambda basket: [(item, 1) for item in basket])
        .reduceByKey(lambda a, b: a + b)
        .filter(lambda x: x[1] >= min_support)
        .cache()
    )
    freq_map = singles.collectAsMap()

    def pair_buckets(basket: list[int]) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for a, b in combinations(sorted(basket), 2):
            out.append((pair_bucket(a, b, num_buckets), 1))
        return out

    bucket_counts = (
        rdd.flatMap(pair_buckets).reduceByKey(lambda a, b: a + b).collectAsMap()
    )
    hash_table = np.zeros(num_buckets, dtype=np.int64)
    for idx, c in bucket_counts.items():
        hash_table[idx] = c
    bitmap = hash_table >= min_support

    def filtered_pairs(basket: list[int]) -> list[tuple[frozenset[int], int]]:
        items = sorted(x for x in basket if x in freq_map)
        acc: list[tuple[frozenset[int], int]] = []
        for a, b in combinations(items, 2):
            if bitmap[pair_bucket(a, b, num_buckets)]:
                acc.append((frozenset((a, b)), 1))
        return acc

    pair_map = dict(
        rdd.map(filtered_pairs)
        .flatMap(lambda xs: xs)
        .reduceByKey(lambda a, b: a + b)
        .filter(lambda x: x[1] >= min_support)
        .collect()
    )
    return dict(freq_map), pair_map


def create_local_spark(app_name: str = "mba-local") -> SparkSession:
    if not _HAS_SPARK:
        raise RuntimeError("pyspark is not installed. pip install pyspark")
    return SparkSession.builder.master("local[*]").appName(app_name).getOrCreate()
