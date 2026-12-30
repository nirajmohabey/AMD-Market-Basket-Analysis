from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.apriori import mine_apriori
from algorithms.fp_growth import mine_fp_growth
from algorithms.pcy import mine_pcy_pairs
from configs.settings import load_settings
from evaluation.benchmarks import run_benchmark_suite
from evaluation.correctness import (
    compare_itemsets,
    compare_pair_mining,
    pairs_from_itemsets,
    singletons_from_itemsets,
)
from pipeline.basket_builder import BasketDataset, build_baskets_from_actors_csv
from pipeline.synthetic import group_recovery, make_synthetic_baskets, trivial_id_map
from pipeline.writer import itemsets_to_jsonable, write_json
from recommendation.engine import RecommendationEngine


def _effective_min_support(n_tx: int, min_sup: int, frac: float | None) -> int:
    if frac is not None:
        return max(1, int(frac * n_tx))
    return min_sup


def cmd_ingest_check(config: str | None) -> int:
    from pipeline.data_contract import missing_csv_message

    settings = load_settings(config)
    csv_path = ROOT / settings.paths.actors_csv
    if not csv_path.is_file():
        print(missing_csv_message(csv_path), file=sys.stderr)
        print(
            "\ningest-check: validates CSV on disk only. "
            "For the default synthetic pipeline, run: python main.py mine",
            file=sys.stderr,
        )
        return 1
    ds = build_baskets_from_actors_csv(
        csv_path,
        sample_fraction=settings.pipeline.sample_fraction,
        random_seed=settings.pipeline.random_seed,
        min_basket_size=settings.pipeline.min_basket_size,
    )
    print(f"Baskets: {len(ds.transactions)} (min size filter applied)")
    print(f"Unique actors (items): {len(ds.id_to_name)}")
    return 0


def cmd_mine_entry(args: argparse.Namespace) -> int:
    """Resolve --csv / --synthetic and delegate to cmd_mine."""
    if args.csv and args.synthetic:
        print(
            "Specify at most one of --csv and --synthetic.",
            file=sys.stderr,
        )
        return 2
    use_synthetic = not args.csv
    return cmd_mine(args.config, synthetic=use_synthetic)


def cmd_mine(config: str | None, synthetic: bool) -> int:
    settings = load_settings(config)
    out_dir = ROOT / settings.paths.output_dir

    if synthetic:
        txs = make_synthetic_baskets(
            n_transactions=settings.synthetic.n_transactions,
            n_items=settings.synthetic.n_items,
            avg_basket_size=settings.synthetic.avg_basket_size,
            seed=settings.pipeline.random_seed,
            groups=settings.synthetic.planted_groups,
            group_rate=settings.synthetic.group_rate,
        )
        id_to_name, name_to_id = trivial_id_map(txs)
        ds = BasketDataset(
            transactions=txs,
            id_to_name=id_to_name,
            name_to_id=name_to_id,
            n_movies=len(txs),
        )
        print(
            "Using deterministic synthetic baskets (default mode; seed in configs/default.yaml)."
        )
    else:
        csv_path = ROOT / settings.paths.actors_csv
        try:
            ds = build_baskets_from_actors_csv(
                csv_path,
                sample_fraction=settings.pipeline.sample_fraction,
                random_seed=settings.pipeline.random_seed,
                min_basket_size=settings.pipeline.min_basket_size,
            )
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            return 1
        except ValueError as e:
            print(f"CSV validation error: {str(e)!r}", file=sys.stderr)
            return 1

    txs = ds.transactions
    n_tx = len(txs)
    ms = _effective_min_support(
        n_tx, settings.mining.min_support, settings.mining.min_support_fraction
    )
    max_k = settings.mining.max_itemset_size
    buckets = settings.mining.pcy_bucket_count

    print(f"Transactions: {n_tx}, min_support={ms}, max_k={max_k}")

    itemsets_ap = mine_apriori(txs, ms, max_itemset_size=max_k)
    itemsets_fp = mine_fp_growth(txs, ms, max_itemset_size=max_k)
    _, pairs_pcy = mine_pcy_pairs(txs, ms, buckets)

    pairs_ap = pairs_from_itemsets(itemsets_ap)
    ok_pairs, msgs = compare_pair_mining(pairs_ap, pairs_pcy)
    if not ok_pairs:
        print("PCY vs Apriori pair mismatch:")
        for m in msgs:
            print(f"  - {m}")
        return 1

    ok_fp, fp_msgs = compare_itemsets(itemsets_ap, itemsets_fp)
    if not ok_fp:
        print("FP-Growth vs Apriori mismatch:")
        for m in fp_msgs[:20]:
            print(f"  - {m}")
        return 1

    print("Correctness: Apriori, PCY (pairs), FP-Growth agree.")

    singletons = singletons_from_itemsets(itemsets_ap)
    recovery = None
    if synthetic and settings.synthetic.planted_groups:
        recovery = group_recovery(pairs_ap, singletons, n_tx, settings.synthetic.planted_groups)
        print(
            f"Planted pairs: {recovery['found_at_the_top']} of {recovery['planted_pairs']} are the strongest by lift "
            f"(lowest {recovery['lowest_planted_lift']}, best random pair {recovery['highest_other_lift']})."
        )
    write_json(
        out_dir / "frequent_itemsets.json",
        {
            "metadata": {
                "planted_group_recovery": recovery,
                "n_transactions": n_tx,
                "min_support": ms,
                "max_itemset_size": max_k,
                "algorithms": ["apriori", "pcy_pairs", "fp_growth"],
            },
            "itemsets": itemsets_to_jsonable(
                itemsets_ap, ds.id_to_name, max_size=max_k, limit=50_000
            ),
        },
    )

    write_json(
        out_dir / "frequent_pairs_top.json",
        itemsets_to_jsonable(pairs_ap, ds.id_to_name, max_size=2, limit=500),
    )

    engine = RecommendationEngine(
        id_to_name=ds.id_to_name,
        singleton_support=singletons,
        pair_support=pairs_ap,
        n_transactions=n_tx,
        min_confidence=settings.recommendation.min_confidence,
    )
    RecommendationEngine.save(engine, out_dir / "recommendation_model.json")
    print(f"Wrote artifacts under {out_dir}")
    return 0


def cmd_benchmark(config: str | None) -> int:
    settings = load_settings(config)
    out = ROOT / settings.paths.output_dir / "benchmarks.json"
    rows = run_benchmark_suite(settings, output_path=out)
    print(f"Wrote {out}")
    for r in rows:
        print(
            f"  {r.algorithm:22} n={r.n_transactions:<7} time={r.wall_time_sec:.3f}s "
            f"rss_delta~{r.rss_delta_mb:.1f}MB"
        )
    return 0


def cmd_recommend(item: str, top_k: int, config: str | None) -> int:
    settings = load_settings(config)
    model_path = ROOT / settings.paths.output_dir / "recommendation_model.json"
    if not model_path.is_file():
        print("Run `python main.py mine` first.", file=sys.stderr)
        return 1
    engine = RecommendationEngine.load(model_path)
    item_id = engine.resolve_item(item)
    if item_id is None:
        print("Unknown item. Try an exact actor/item name from your dataset.", file=sys.stderr)
        return 1
    rules = engine.recommend_by_id(item_id, top_k)
    if not rules:
        print(
            "No rules met the confidence threshold. "
            "Lower `recommendation.min_confidence` in configs/default.yaml and re-run `mine`."
        )
        return 0
    for r in rules:
        print(
            f"{r.antecedent!r} -> {r.consequent!r}  "
            f"conf={r.confidence} lift={r.lift} support={r.support}"
        )
    return 0


def cmd_serve(host: str, port: int, config: str | None) -> int:
    settings = load_settings(config)
    model_path = ROOT / settings.paths.output_dir / "recommendation_model.json"
    if not model_path.is_file():
        print("Run `python main.py mine` first.", file=sys.stderr)
        return 1
    from api.app import create_app

    api_app = create_app(model_path)
    uvicorn.run(api_app, host=host, port=port, log_level="info", limit_concurrency=32)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Scalable market-basket mining, benchmarks, and recommendations."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest-check", help="Verify CSV and report basket stats")
    p_ingest.add_argument("-c", "--config", default=None, help="Path to YAML config")
    p_ingest.set_defaults(_run=lambda a: cmd_ingest_check(a.config))

    p_mine = sub.add_parser(
        "mine",
        help="Mine itemsets and build recommendation model (default: synthetic data, no CSV)",
    )
    p_mine.add_argument(
        "--csv",
        action="store_true",
        help="Load baskets from CSV at paths.actors_csv (see README: Data contract)",
    )
    p_mine.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic baskets (default when --csv is omitted); optional explicit flag",
    )
    p_mine.add_argument("-c", "--config", default=None, help="Path to YAML config")
    p_mine.set_defaults(_run=cmd_mine_entry)

    p_bench = sub.add_parser("benchmark", help="Run scalability benchmarks (synthetic)")
    p_bench.add_argument("-c", "--config", default=None, help="Path to YAML config")
    p_bench.set_defaults(_run=lambda a: cmd_benchmark(a.config))

    p_rec = sub.add_parser("recommend", help="CLI recommendations from saved model")
    p_rec.add_argument("item", help="Item / actor name")
    p_rec.add_argument("-k", "--top-k", type=int, default=15)
    p_rec.add_argument("-c", "--config", default=None, help="Path to YAML config")
    p_rec.set_defaults(_run=lambda a: cmd_recommend(a.item, a.top_k, a.config))

    p_srv = sub.add_parser("serve", help="Start FastAPI (GET /recommend, /health)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("-c", "--config", default=None, help="Path to YAML config")
    p_srv.set_defaults(_run=lambda a: cmd_serve(a.host, a.port, a.config))

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        code: int = args._run(args)
    except ValueError as exc:
        print(f"Invalid input: {str(exc)!r}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
