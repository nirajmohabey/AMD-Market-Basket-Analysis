"""Deterministic bucket index for PCY / Spark PCY (no Python hash() randomization)."""


def pair_bucket(item_a: int, item_b: int, num_buckets: int) -> int:
    """
    Map an unordered pair of item ids to [0, num_buckets).

    Uses fixed integer mixing so results are identical across processes,
    Python versions, and Spark executors.
    """
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    a, b = (item_a, item_b) if item_a <= item_b else (item_b, item_a)
    # Mixing similar to Knuth multiplicative hashing on 64-bit space
    x = (a * 1_000_003) ^ (b * 982_451_653)
    x = (x ^ (x >> 16)) * 0x85EBCA6B
    x = (x ^ (x >> 13)) * 0xC2B2AE35
    x = x ^ (x >> 16)
    return x % num_buckets
