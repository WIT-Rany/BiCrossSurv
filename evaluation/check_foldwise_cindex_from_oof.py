# -*- coding: utf-8 -*-
import os
import re
import json
import argparse
import numpy as np
import pandas as pd

from sksurv.util import Surv
from sksurv.metrics import concordance_index_ipcw, concordance_index_censored


def normalize_id(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().replace("_", "-")
    x = re.sub(r"\s+", "", x)
    return x


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def calc_harrell(time, status, risk):
    return float(concordance_index_censored(
        status.astype(bool), time.astype(float), risk.astype(float)
    )[0])


def calc_uno(time, status, risk):
    y = Surv.from_arrays(event=status.astype(bool), time=time.astype(float))
    return float(concordance_index_ipcw(y, y, risk.astype(float))[0])


def load_model(path):
    df = read_table(path).copy()
    df["ID"] = df["ID"].map(normalize_id)
    req = {"ID", "time", "status", "risk", "fold"}
    if not req.issubset(df.columns):
        raise ValueError(f"{path} must contain columns: {req}")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["status"] = pd.to_numeric(df["status"], errors="coerce").astype(int)
    df["risk"] = pd.to_numeric(df["risk"], errors="coerce")
    df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype(int)
    df = df.dropna(subset=["ID", "time", "status", "risk", "fold"]).copy()
    return df


def summarize_one_model(name, path):
    df = load_model(path)
    fold_rows = []

    for f in sorted(df["fold"].unique()):
        sub = df[df["fold"] == f].copy()
        harrell = calc_harrell(sub["time"].values, sub["status"].values, sub["risk"].values)
        uno = calc_uno(sub["time"].values, sub["status"].values, sub["risk"].values)
        fold_rows.append({
            "model": name,
            "fold": int(f),
            "n": len(sub),
            "events": int(sub["status"].sum()),
            "harrell_cindex": harrell,
            "uno_cindex": uno,
        })

    fold_df = pd.DataFrame(fold_rows)
    summary = {
        "model": name,
        "harrell_mean": fold_df["harrell_cindex"].mean(),
        "harrell_std": fold_df["harrell_cindex"].std(ddof=1),
        "uno_mean": fold_df["uno_cindex"].mean(),
        "uno_std": fold_df["uno_cindex"].std(ddof=1),
    }
    return fold_df, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_json", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.models_json, "r", encoding="utf-8") as f:
        models = json.load(f)

    all_fold = []
    all_summary = []

    for name, path in models.items():
        fold_df, summary = summarize_one_model(name, path)
        all_fold.append(fold_df)
        all_summary.append(summary)

    fold_df = pd.concat(all_fold, ignore_index=True)
    summary_df = pd.DataFrame(all_summary).sort_values("harrell_mean", ascending=False).reset_index(drop=True)

    fold_csv = os.path.join(args.out_dir, "foldwise_cindex_details.csv")
    summary_csv = os.path.join(args.out_dir, "foldwise_cindex_summary.csv")

    fold_df.to_csv(fold_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("=" * 100)
    print(f"Saved fold details to: {fold_csv}")
    print(f"Saved summary to: {summary_csv}")


if __name__ == "__main__":
    main()