# -*- coding: utf-8 -*-
import os
import itertools
import argparse
import numpy as np
import pandas as pd


def exact_sign_flip_pvalue(diffs):
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    obs = np.mean(diffs)

    all_means = []
    for signs in itertools.product([-1, 1], repeat=n):
        signed = diffs * np.array(signs)
        all_means.append(np.mean(signed))
    all_means = np.asarray(all_means)

    p = np.mean(np.abs(all_means) >= abs(obs))
    return float(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--foldwise_csv", type=str, required=True)
    parser.add_argument("--reference_model", type=str, default="Bi-CrossSurv")
    parser.add_argument("--metric", type=str, default="harrell_cindex",
                        choices=["harrell_cindex", "uno_cindex"])
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.foldwise_csv)

    req = {"model", "fold", args.metric}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {req}")

    ref_df = df[df["model"] == args.reference_model][["fold", args.metric]].copy()
    ref_df = ref_df.rename(columns={args.metric: "ref_metric"})

    rows = []
    for model_name in df["model"].unique():
        if model_name == args.reference_model:
            continue

        cmp_df = df[df["model"] == model_name][["fold", args.metric]].copy()
        cmp_df = cmp_df.rename(columns={args.metric: "cmp_metric"})

        merged = ref_df.merge(cmp_df, on="fold", how="inner").sort_values("fold")
        diffs = merged["ref_metric"].values - merged["cmp_metric"].values

        row = {
            "reference_model": args.reference_model,
            "compare_model": model_name,
            "metric": args.metric,
            "n_folds": len(diffs),
            "ref_mean": merged["ref_metric"].mean(),
            "cmp_mean": merged["cmp_metric"].mean(),
            "delta_mean": np.mean(diffs),
            "fold_diffs": ",".join([f"{x:.6f}" for x in diffs]),
            "p_exact_signflip": exact_sign_flip_pvalue(diffs),
        }
        rows.append(row)

    out_df = pd.DataFrame(rows).sort_values("delta_mean", ascending=False).reset_index(drop=True)
    out_df.to_csv(args.out_csv, index=False)

    print("=" * 100)
    print(out_df.to_string(index=False))
    print("=" * 100)
    print(f"Saved to: {args.out_csv}")


if __name__ == "__main__":
    main()