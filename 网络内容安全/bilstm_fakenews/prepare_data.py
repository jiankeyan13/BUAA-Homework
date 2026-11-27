"""
Merge Combined Corpus CSV shards, verify exact counts (79,522 / 7,011),
compute dataset EDA statistics for plotting, and precompute tokenized caches
for all four cleaning modes.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from data_utils import load_or_merge_corpus
from train_eval import get_tokenized_cache

RE_MOJIBAKE = re.compile(r"â€|Ã|Â")
RE_URL = re.compile(r"https?://|www\.", re.IGNORECASE)


def compute_eda(train_df, test_df, out_path: Path):
    stats = {}
    for name, df in [("train", train_df), ("test", test_df)]:
        stmts = df["Statement"].tolist()
        labels = df["Label"].to_numpy()
        word_lens = np.array([len(s.split()) for s in stmts], dtype=np.int32)
        has_moji = np.array([bool(RE_MOJIBAKE.search(s)) for s in stmts])
        has_excl = np.array(["!" in s for s in stmts])
        has_url = np.array([bool(RE_URL.search(s)) for s in stmts])

        n0 = int((labels == 0).sum())
        n1 = int((labels == 1).sum())
        m0 = int((has_moji & (labels == 0)).sum())
        m1 = int((has_moji & (labels == 1)).sum())
        e0 = int((has_excl & (labels == 0)).sum())
        e1 = int((has_excl & (labels == 1)).sum())
        u0 = int((has_url & (labels == 0)).sum())
        u1 = int((has_url & (labels == 1)).sum())

        stats[name] = {
            "total": int(len(df)),
            "unique_texts": int(df["Statement"].nunique()),
            "duplicates": int(len(df) - df["Statement"].nunique()),
            "label_counts": {"0": n0, "1": n1},
            "mojibake_counts": {"0": m0, "1": m1},
            "mojibake_rates": {"0": m0 / max(1, n0), "1": m1 / max(1, n1)},
            "excl_rates": {"0": e0 / max(1, n0), "1": e1 / max(1, n1)},
            "url_rates": {"0": u0 / max(1, n0), "1": u1 / max(1, n1)},
            "word_len_quantiles": {
                "p10": int(np.percentile(word_lens, 10)),
                "p25": int(np.percentile(word_lens, 25)),
                "p50": int(np.percentile(word_lens, 50)),
                "p75": int(np.percentile(word_lens, 75)),
                "p90": int(np.percentile(word_lens, 90)),
                "p95": int(np.percentile(word_lens, 95)),
                "max": int(word_lens.max()),
                "mean": float(word_lens.mean()),
            },
            "word_lens_sample": word_lens.tolist(),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(stats, fp, indent=2)
    print(f"[EDA] Saved dataset statistics to {out_path}")


def main():
    data_root = Path("../data/Combined_Corpus")
    cache_dir = Path("cache")
    results_dir = Path("results")

    t0 = time.time()
    train_df, test_df = load_or_merge_corpus(data_root, cache_dir)
    print(f"[Merge] Verified Train={len(train_df)}, Test={len(test_df)} in {time.time() - t0:.1f}s")

    compute_eda(train_df, test_df, results_dir / "eda_stats.json")

    for mode in ["raw", "fix_basic", "alpha_clean", "paper_heavy"]:
        payload = get_tokenized_cache(mode, data_root, cache_dir, num_workers=16)
        avg_tr = np.mean([len(x) for x in payload["train_tokens"]])
        avg_te = np.mean([len(x) for x in payload["test_tokens"]])
        print(f"  mode={mode:12s} | avg_train_tokens={avg_tr:6.1f} | avg_test_tokens={avg_te:6.1f}")


if __name__ == "__main__":
    main()
