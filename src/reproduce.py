"""Retrain the headline retrieval and reranking comparison in a fresh directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--synthetic", action="store_true", help="smoke test using generated data")
    modes.add_argument("--all", action="store_true", help="include offline ablations and cold start")
    args = parser.parse_args()
    raw = ROOT / "data/raw"
    if not args.synthetic:
        missing = [name for name in ("articles.csv", "customers.csv", "transactions_train.csv")
                   if not (raw / name).is_file()]
        if missing:
            parser.error(f"Missing H&M files in {raw}: {', '.join(missing)}. See README.md.")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="synthetic-" if args.synthetic else "hm-", dir=runs))
    print(f"Run directory: {work}", flush=True)
    shutil.copytree((ROOT / "demo" if args.synthetic else ROOT) / "configs", work / "configs")
    report = work / "report"
    report.mkdir()
    env = dict(os.environ, PYTHONHASHSEED=str(SEED), PYTHONUTF8="1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))

    def run(script, *options):
        print("Running", script, *options, flush=True)
        entry = [str(ROOT / "src" / script)] if script.endswith(".py") else ["-m", script]
        subprocess.run([sys.executable, "-u", *entry, *options],
                       cwd=work, env=env, check=True)

    if args.synthetic:
        print("Synthetic smoke test only. These are not H&M results.")
        from build_demo import build_data, check_fingerprints, load_contract, load_shop
        original = Path.cwd()
        try:
            os.chdir(work)
            check_fingerprints(build_data(load_shop(), load_contract()), False)
        finally:
            os.chdir(original)
    else:
        config = work / "configs/contract.yaml"
        contract = yaml.safe_load(config.read_text(encoding="utf-8"))
        contract["raw_dir"] = str(raw)
        config.write_text(yaml.safe_dump(contract, sort_keys=False), encoding="utf-8")
        run("prepare_data.py")
        run("popularity_baseline.py")

    for split in ("rerank_train", "validation"):
        run("train.py", "--split", split, "--tower", "hybrid", "--seed", str(SEED))
    run("train_reranker.py", "--epochs", "5", "--seed", str(SEED))
    run("train.py", "--split", "test", "--tower", "hybrid", "--seed", str(SEED))
    run("evaluate_reranker.py")

    if args.all:
        run("compare_item_towers.py")
        for split in ("validation", "test"):
            run("train_preference_encoder.py", "--split", split, "--tower", "hybrid", "--seed", str(SEED))
            run("evaluate_cold_start.py", "--split", split, "--tower", "hybrid")
        run("src.benchmark_inference", "--hnsw-ef-search", "1024",
            "--output", "report/inference_validation_ef1024.json")

    retrieval = json.loads((report / "part2_retrieval_test_hybrid.json").read_text())
    ranking = json.loads((report / "part3_reranker_test.json").read_text())
    if retrieval["num_shoppers"] != ranking["shoppers"]:
        raise ValueError("Retrieval and ranking shopper counts differ")
    print(f"Shoppers: {ranking['shoppers']}, Recall@200: {retrieval['exact_flat_ip']['overall_recall@200']:.6f}")
    for method, groups in ranking["metrics"].items():
        scores = groups["all_shoppers"]
        print(f"{method}: NDCG@12={scores['ndcg@12']:.6f} MAP@12={scores['map@12']:.6f}")
    print(f"Reports: {report}")


if __name__ == "__main__":
    main()
