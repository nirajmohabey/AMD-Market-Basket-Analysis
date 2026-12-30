# Market-basket analysis

## 1. Executive Summary

Which items keep turning up together? Given a CSV of actors and movies it finds actors who share films. The default run uses generated baskets with known groups. Apriori, PCY, and FP-Growth find recurring combinations. The CLI and API return related items with confidence and lift scores.

## 2. Problem

Given many transactions (baskets), find **frequent itemsets** and **association rules** at scale. Naïve counting explodes as item space and basket size grow; different algorithms trade off **I/O passes**, **memory**, **candidate generation**, and **distributed** execution.

## 3. Solution

- **Pipeline**: Baskets (synthetic **or** CSV) → algorithms (`algorithms/`) → validated outputs → recommendation index (`recommendation/`) → **CLI** or **REST** (`api/`).
- **Correctness**: On every `mine` run, **PCY pair counts** and **FP-Growth itemsets** are checked against **Apriori** (reference).
- **Production hygiene**: YAML config, structured JSON artifacts, `pytest`, no `google.colab`, no warning suppression, deterministic PCY hashing shared with Spark. **No bundled datasets and no auto-downloads**—data is always explicit.

## 4. Data handling

### 4.1 Repository layout (no committed datasets)

- `data/raw/` is tracked with **`.gitkeep` only**. Real CSV/ZIP files are **not** committed (see `.gitignore`).
- The project is designed to **run without any downloaded file**: the default path uses **deterministic synthetic baskets**.

### 4.2 Primary mode — synthetic (default, reproducible)

**Default command (no CSV required):**

```bash
python main.py mine
```

This builds baskets with `pipeline/synthetic.py` using the `synthetic` section of `configs/default.yaml` and `pipeline.random_seed`. Items are drawn at random, and three groups of related items are added to about 2% of the baskets. The run reports whether the algorithms find them: all 10 planted pairs come out on top, with a lift of at least 10.5 against 3.3 for the best random pair. The same config and code produce the **same baskets** on every run—suitable for CI, demos, and portfolio review.

**Explicit flag (equivalent to default):**

```bash
python main.py mine --synthetic
```

Use `--synthetic` in scripts or docs when you want to make the mode obvious. **`mine` and `mine --synthetic` are equivalent** when `--csv` is not set.

### 4.3 Data contract — optional CSV (`mine --csv`)

When you opt in with **`python main.py mine --csv`**, the pipeline reads **exactly one** file whose path comes from **`paths.actors_csv`** in `configs/default.yaml` (default: `data/raw/actors.csv`).

| Requirement | Specification |
|-------------|----------------|
| **Default path** | `data/raw/actors.csv` (configurable) |
| **Format** | UTF-8 CSV with header row |
| **Required columns** | `id`, `name` |
| **Semantics** | `id` = basket / transaction identifier (e.g. movie id). `name` = item label in that basket (e.g. actor name). One row = one membership of `name` in basket `id`. |
| **Typing** | `id` must be integer-valued after stripping blanks. `name` non-empty string after strip. |
| **Duplicates** | Duplicate (`id`, `name`) rows are tolerated; the basket is the set of distinct items per `id`. |
| **Letter case** | Names that differ only by case or outer spaces are one item. Support counts use the same rule as lookup. Results show the first spelling in the file. |

The local CSV reader accepts up to 8 MiB, 100,000 rows, 20,000 baskets,
10,000 unique labels and 32 distinct items per basket. Lines are limited to
4,096 characters and labels to 128 printable characters. These checks run
before sampling. Apriori allows up to five levels, two million combination
visits per level and 200,000 candidates or results. Split large feeds before
processing. For supplier files, isolate each job in a container with no
network, a read-only input mount, one CPU, 1 GiB memory, a 256 MiB output
quota and a 5-minute wall-clock timeout enforced by the job runner.

**Example schema (first rows):**

| id | name |
|----|------|
| 1001 | Actor A |
| 1001 | Actor B |
| 1002 | Actor B |

→ Baskets: `{1001 → {Actor A, Actor B}, 1002 → {Actor B}}` (then encoded to integer item ids internally).

The repository **does not** download this file. You obtain it through your own source (e.g. export, licensed dataset) and place it at the configured path.

### 4.4 Optional real data — manual steps

1. Acquire a CSV that satisfies the **Data contract** above.
2. Save it as **`data/raw/actors.csv`** (or set `paths.actors_csv` in YAML to another path).
3. Run **`python main.py mine --csv`**.
4. Optional: **`python main.py ingest-check`** validates the file and prints basket/item counts (fails with instructions if the file is missing).

### 4.5 Fail-safe behavior (no silent failures)

- **`mine`** (default): never reads disk for baskets; no missing-file case.
- **`mine --csv`**: if the file is missing or columns are wrong, the process **exits non-zero** with a message that:
  - shows the **expected path**,
  - reminds you there is **no auto-download**,
  - points to **default `mine`** / **`mine --synthetic`**, and
  - points to this README for the contract.
- **`ingest-check`**: if the CSV is missing, prints the same style of guidance and exits **non-zero**.

### 4.6 No auto-download policy

There is **no** Kaggle API, `curl`, or hidden HTTP fetch in this codebase. External data is **always** user-supplied and explicit.

## 5. Architecture (text diagram)

```
Default: synthetic baskets (pipeline/synthetic.py, seed from config)
        │
        │  optional:  python main.py mine --csv  →  data/raw/actors.csv
        ▼
┌───────────────────┐
│  Basket builder   │  basket id → frozenset(item_id)
└─────────┬─────────┘
          ▼
┌─────────────────────────────────────────────────────────┐
│  Algorithms                                              │
│  • Apriori (k ≤ max_itemset_size)                        │
│  • PCY pairs (bitmap + pair_bucket hash)                 │
│  • FP-Growth (same itemsets as Apriori, validated)       │
│  • Spark (optional): Apriori pairs, PCY pairs, local[*] │
└─────────┬───────────────────────────────────────────────┘
          ▼
┌───────────────────┐     ┌────────────────────┐
│  outputs/*.json   │────▶│ RecommendationEngine│
└───────────────────┘     └─────────┬──────────┘
                                    ▼
                          CLI `recommend`  /  FastAPI `/recommend`
```

## 6. Algorithms

| Component | Role |
|-----------|------|
| **Apriori** | Canonical level-wise mining; **sorted join** of (k−1)-itemsets + prune; configurable **max itemset size**. |
| **PCY** | Two-pass **pair** mining: bucket counts + bitmap; **deterministic** `pair_bucket` (no Python `hash()`). |
| **FP-Growth** | Compact FP-tree; same frequent itemsets as Apriori (validated in tests and `mine`). |
| **Spark** | Same logic as local miners for **pairs**; enabled via `benchmark.enable_spark` + `pip install pyspark`. |

## 7. Scalability & benchmarks

```bash
python main.py benchmark
```

Writes `outputs/benchmarks.json`. The harness uses **synthetic** baskets, **pair-limited** `max_k` for timing stability, and **adaptive** `min_support` proportional to `n` so candidate sets stay tractable—this isolates **algorithmic** costs rather than pathological pair explosions.

**How to read results (rules of thumb)**:

- **FP-Growth** often wins on **dense** or **many-transaction** workloads by avoiding explicit candidate enumeration.
- **PCY** reduces **pair** counting vs plain Apriori when many buckets are infrequent (bitmap pruning)—extra cost: large bucket array + first-pass hashing.
- **Apriori (k>2)** is clear and correct but **candidate sets** can blow up; use higher support or FP-Growth for large k.
- **Spark (local[*])** demonstrates the **API** and shuffle pattern; real clusters need partitioning, skew handling, and JVM tuning—JVM memory is not fully reflected in process RSS.

## 8. Recommendation system

Rules are built from **frequent pairs** and **singleton** supports:

- **Confidence** P(B|A) = support(A∪B) / support(A)
- **Lift** = confidence / P(B)

The engine uses exact case-insensitive lookup after trimming whitespace.
Use a complete item name of up to 128 characters. The API accepts a maximum
2 KiB query string and 120 recommendation requests per minute per process.
The CLI server limits concurrency to 32. For non-loopback deployments, use a
reverse proxy limiting request targets to 2 KiB, client rates to 120 requests
per minute and concurrent requests to 32 or fewer.

## 9. API / usage

**CLI**

```bash
python main.py mine                      # default: deterministic synthetic baskets (no CSV)
python main.py mine --synthetic          # same as above (explicit)
python main.py mine --csv                # requires data/raw/actors.csv (see §4 Data contract)
python main.py ingest-check              # validate CSV on disk (exits 1 if missing)
python main.py recommend "item_51" -k 10
python main.py serve --host 127.0.0.1 --port 8000
```

**REST (after `mine`)**

- `GET /health`
- `GET /recommend?item=Actor+Name&top_k=15`

## 10. Setup

```bash
cd "AMD Market Basket Analysis"
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

**Optional CSV workflow**

1. Place your CSV at `data/raw/actors.csv` (or change `paths.actors_csv` in `configs/default.yaml`).
2. Tune `configs/default.yaml` (`min_support`, `sample_fraction`, `recommendation.min_confidence`).
3. Run `python main.py mine --csv`.

**Tests**

```bash
python -m pytest tests -q
```

## 11. Why this matters

This is no longer a single homework notebook: it is a **modular**, **tested**, **config-driven** pipeline with **algorithmic depth** (Apriori + PCY + FP-Growth + optional Spark), **correctness gates**, and a **user-facing recommendation surface**—the combination hiring loops look for in strong ML systems portfolios.

---

*Original course idea (movie–actor baskets) has been rebuilt into this repository structure; prior notebook-only artifacts were removed in favor of importable code and services.*
