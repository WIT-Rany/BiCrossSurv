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
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def find_first_existing(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def detect_risk_col(df):
    candidates = ["risk", "risk_score", "pred_risk", "prediction", "pred", "oof_risk"]
    c = find_first_existing(df.columns, candidates)
    if c is not None:
        return c

    numeric_cols = [x for x in df.columns if pd.api.types.is_numeric_dtype(df[x])]
    numeric_cols = [x for x in numeric_cols if x.lower() not in {"time", "status", "event", "fold"}]
    if len(numeric_cols) == 1:
        return numeric_cols[0]

    raise ValueError(f"Cannot detect risk column from: {df.columns.tolist()}")


def load_clinical(clinical_path):
    cli = read_table(clinical_path).copy()
    if "ID" not in cli.columns:
        raise ValueError("Clinical file must contain column 'ID'")

    cli["ID"] = cli["ID"].map(normalize_id)

    time_col = find_first_existing(cli.columns, ["time", "Time", "OS_time", "T_time"])
    status_col = find_first_existing(cli.columns, ["status", "Status", "event", "E_event"])

    if time_col is None or status_col is None:
        raise ValueError(f"Clinical file must contain time/status columns. Current columns: {cli.columns.tolist()}")

    cli = cli[["ID", time_col, status_col]].copy()
    cli = cli.rename(columns={time_col: "time", status_col: "status"})
    cli["time"] = pd.to_numeric(cli["time"], errors="coerce")
    cli["status"] = pd.to_numeric(cli["status"], errors="coerce")
    cli = cli.dropna(subset=["ID", "time", "status"]).copy()
    cli["status"] = cli["status"].astype(int)
    return cli


def load_model_oof(path):
    df = read_table(path).copy()
    if "ID" not in df.columns:
        raise ValueError(f"OOF file must contain 'ID': {path}")
    df["ID"] = df["ID"].map(normalize_id)
    risk_col = detect_risk_col(df)
    out = df[["ID", risk_col]].copy()
    out = out.rename(columns={risk_col: "risk"})
    out["risk"] = pd.to_numeric(out["risk"], errors="coerce")
    out = out.dropna(subset=["ID", "risk"]).copy()
    return out


def calc_uno_cindex(y, risk, tau=None):
    return float(concordance_index_ipcw(y, y, risk, tau=tau)[0])


def calc_harrell_cindex(time, status, risk):
    return float(concordance_index_censored(status.astype(bool), time.astype(float), risk.astype(float))[0])


def paired_bootstrap_compare(df, n_boot=2000, seed=2026, tau=None):
    rng = np.random.default_rng(seed)

    time = df["time"].values.astype(float)
    status = df["status"].values.astype(int)
    risk_ref = df["risk_ref"].values.astype(float)
    risk_cmp = df["risk_cmp"].values.astype(float)

    y = Surv.from_arrays(event=status.astype(bool), time=time)

    uno_ref = calc_uno_cindex(y, risk_ref, tau=tau)
    uno_cmp = calc_uno_cindex(y, risk_cmp, tau=tau)
    harrell_ref = calc_harrell_cindex(time, status, risk_ref)
    harrell_cmp = calc_harrell_cindex(time, status, risk_cmp)

    point_delta_uno = uno_ref - uno_cmp
    point_delta_harrell = harrell_ref - harrell_cmp

    boot_rows = []
    n = len(df)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = df.iloc[idx].reset_index(drop=True)

        if sub["status"].nunique() < 2:
            continue

        t = sub["time"].values.astype(float)
        s = sub["status"].values.astype(int)
        rr = sub["risk_ref"].values.astype(float)
        rc = sub["risk_cmp"].values.astype(float)

        try:
            yb = Surv.from_arrays(event=s.astype(bool), time=t)

            uno_r_b = calc_uno_cindex(yb, rr, tau=tau)
            uno_c_b = calc_uno_cindex(yb, rc, tau=tau)
            harrell_r_b = calc_harrell_cindex(t, s, rr)
            harrell_c_b = calc_harrell_cindex(t, s, rc)

            boot_rows.append({
                "delta_uno": uno_r_b - uno_c_b,
                "delta_harrell": harrell_r_b - harrell_c_b,
            })
        except Exception:
            continue

    boot_df = pd.DataFrame(boot_rows)
    if len(boot_df) == 0:
        raise RuntimeError("No successful bootstrap resamples.")

    uno_ci_low, uno_ci_high = np.percentile(boot_df["delta_uno"], [2.5, 97.5])
    harrell_ci_low, harrell_ci_high = np.percentile(boot_df["delta_harrell"], [2.5, 97.5])

    p_uno = 2 * min(
        (boot_df["delta_uno"] <= 0).mean(),
        (boot_df["delta_uno"] >= 0).mean()
    )
    p_harrell = 2 * min(
        (boot_df["delta_harrell"] <= 0).mean(),
        (boot_df["delta_harrell"] >= 0).mean()
    )

    result = {
        "n_patients": int(n),
        "n_events": int(df["status"].sum()),
        "uno_ref": uno_ref,
        "uno_cmp": uno_cmp,
        "delta_uno": point_delta_uno,
        "delta_uno_ci_low": float(uno_ci_low),
        "delta_uno_ci_high": float(uno_ci_high),
        "p_uno": float(min(p_uno, 1.0)),
        "harrell_ref": harrell_ref,
        "harrell_cmp": harrell_cmp,
        "delta_harrell": point_delta_harrell,
        "delta_harrell_ci_low": float(harrell_ci_low),
        "delta_harrell_ci_high": float(harrell_ci_high),
        "p_harrell": float(min(p_harrell, 1.0)),
        "n_boot_success": int(len(boot_df)),
    }
    return result, boot_df


def benjamini_hochberg(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)

    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adj[i] = prev

    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0, 1)
    return out


def bonferroni(pvals):
    pvals = np.asarray(pvals, dtype=float)
    return np.clip(pvals * len(pvals), 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--reference_path", type=str, required=True)
    parser.add_argument("--reference_name", type=str, default="Bi-CrossSurv")
    parser.add_argument("--compare_json", type=str, required=True,
                        help='JSON file: {"LateFusion-Surv":"path1","Clinical-only":"path2",...}')
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tau", type=float, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cli = load_clinical(args.clinical_path)
    ref = load_model_oof(args.reference_path).rename(columns={"risk": "risk_ref"})

    with open(args.compare_json, "r", encoding="utf-8") as f:
        compare_dict = json.load(f)

    summary_rows = []

    for model_name, model_path in compare_dict.items():
        cmp_df = load_model_oof(model_path).rename(columns={"risk": "risk_cmp"})

        merged = cli.merge(ref, on="ID", how="inner").merge(cmp_df, on="ID", how="inner")
        merged = merged.dropna(subset=["time", "status", "risk_ref", "risk_cmp"]).copy()

        result, boot_df = paired_bootstrap_compare(
            df=merged,
            n_boot=args.n_boot,
            seed=args.seed,
            tau=args.tau
        )

        boot_path = os.path.join(args.out_dir, f"bootstrap_distribution_{model_name.replace('/', '_').replace(' ', '_')}.csv")
        boot_df.to_csv(boot_path, index=False)

        row = {
            "reference_model": args.reference_name,
            "compare_model": model_name,
            **result
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # multiple testing correction on Uno p-values
    summary_df["p_uno_fdr_bh"] = benjamini_hochberg(summary_df["p_uno"].values)
    summary_df["p_uno_bonferroni"] = bonferroni(summary_df["p_uno"].values)

    # 同样可给 Harrell 做校正
    summary_df["p_harrell_fdr_bh"] = benjamini_hochberg(summary_df["p_harrell"].values)
    summary_df["p_harrell_bonferroni"] = bonferroni(summary_df["p_harrell"].values)

    summary_df = summary_df.sort_values("delta_uno", ascending=False).reset_index(drop=True)

    out_csv = os.path.join(args.out_dir, "multi_model_paired_bootstrap_cindex_comparison.csv")
    summary_df.to_csv(out_csv, index=False)

    print("=" * 100)
    print(f"Reference model: {args.reference_name}")
    print(summary_df[[
        "compare_model",
        "uno_ref", "uno_cmp", "delta_uno",
        "delta_uno_ci_low", "delta_uno_ci_high",
        "p_uno", "p_uno_fdr_bh", "p_uno_bonferroni"
    ]].to_string(index=False))
    print("=" * 100)
    print(f"Saved summary to: {out_csv}")
    print("=" * 100)


if __name__ == "__main__":
    main()