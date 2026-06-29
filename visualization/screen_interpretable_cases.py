# -*- coding: utf-8 -*-
import os
import argparse
import itertools
import numpy as np
import pandas as pd


def normalize_id(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def load_data(perturb_path, baseline_path=None):
    pert = pd.read_csv(perturb_path)
    pert["ID"] = pert["ID"].map(normalize_id)
    pert["delta_risk"] = pd.to_numeric(pert["delta_risk"], errors="coerce")
    pert["abs_delta_risk"] = pert["delta_risk"].abs()

    if baseline_path is not None and os.path.exists(baseline_path):
        base = pd.read_csv(baseline_path)
        base["ID"] = base["ID"].map(normalize_id)

        if "baseline_risk_recomputed" not in base.columns:
            if "baseline_risk" in base.columns:
                base = base.rename(columns={"baseline_risk": "baseline_risk_recomputed"})
            else:
                raise ValueError("baseline 文件里缺少 baseline_risk_recomputed 或 baseline_risk 列。")

        base["baseline_risk_recomputed"] = pd.to_numeric(base["baseline_risk_recomputed"], errors="coerce")

    else:
        # 从 perturb 表里反推 baseline 信息
        need_cols = ["ID", "baseline_risk", "time", "status"]
        missing = [c for c in need_cols if c not in pert.columns]
        if missing:
            raise ValueError(f"没有 baseline_path，且 perturb 表里也缺少这些列：{missing}")

        base = pert[need_cols].drop_duplicates("ID").copy()
        base = base.rename(columns={"baseline_risk": "baseline_risk_recomputed"})

    if "status" not in base.columns and "status" in pert.columns:
        status_df = pert[["ID", "status"]].drop_duplicates("ID")
        base = base.merge(status_df, on="ID", how="left")

    if "time" not in base.columns and "time" in pert.columns:
        time_df = pert[["ID", "time"]].drop_duplicates("ID")
        base = base.merge(time_df, on="ID", how="left")

    base["status"] = pd.to_numeric(base["status"], errors="coerce")
    base["time"] = pd.to_numeric(base["time"], errors="coerce")

    return pert, base


def calc_case_score(sub, strong_threshold=0.05, top_k=10):
    vals = sub.set_index("attribute")["delta_risk"].dropna()
    if len(vals) == 0:
        return None

    abs_vals = vals.abs()
    strong = vals[abs_vals >= strong_threshold]

    n_pos = int((strong > 0).sum())
    n_neg = int((strong < 0).sum())
    n_strong = int(len(strong))

    abs_sum = float(abs_vals.sum())
    mean_abs = float(abs_vals.mean())
    max_abs = float(abs_vals.max())
    top3_abs = float(abs_vals.sort_values(ascending=False).head(3).sum())

    # 避免只有一个变量特别大，其余都没变化的病例
    dominance = max_abs / (abs_sum + 1e-8)

    # 优先挑：总扰动强、top项明显、正负方向都有、不是单一变量完全支配的病例
    score = (
        1.00 * abs_sum
        + 1.20 * top3_abs
        + 0.80 * min(n_pos, n_neg)
        + 0.25 * n_strong
        - 1.00 * max(0.0, dominance - 0.65)
    )

    # 如果完全单边，也扣一点，因为图不够有“解释性”
    if n_pos == 0 or n_neg == 0:
        score -= 1.5

    top_attrs = abs_vals.sort_values(ascending=False).head(top_k).index.tolist()
    top_text = "; ".join([f"{a}:{vals[a]:.3f}" for a in top_attrs])

    return {
        "score": score,
        "abs_sum": abs_sum,
        "mean_abs": mean_abs,
        "max_abs": max_abs,
        "top3_abs": top3_abs,
        "dominance": dominance,
        "n_pos_strong": n_pos,
        "n_neg_strong": n_neg,
        "n_strong": n_strong,
        "top_attributes": top_text,
    }


def screen_cases(pert, base, mode="high", top_pool=60, top_n=20, strong_threshold=0.05):
    base = base.dropna(subset=["baseline_risk_recomputed"]).copy()

    if mode == "high":
        # 高风险病例优先从发生事件患者里找；如果没有事件信息，就从风险最高里找
        event_base = base[base["status"] == 1].copy()
        if len(event_base) == 0:
            event_base = base.copy()
        candidates = event_base.sort_values("baseline_risk_recomputed", ascending=False).head(top_pool)

    else:
        # 低风险病例优先从删失患者里找；如果没有删失信息，就从风险最低里找
        cens_base = base[base["status"] == 0].copy()
        if len(cens_base) == 0:
            cens_base = base.copy()
        candidates = cens_base.sort_values("baseline_risk_recomputed", ascending=True).head(top_pool)

    rows = []
    for _, r in candidates.iterrows():
        pid = normalize_id(r["ID"])
        sub = pert[pert["ID"] == pid].copy()
        if len(sub) == 0:
            continue

        score_info = calc_case_score(
            sub,
            strong_threshold=strong_threshold,
            top_k=10
        )

        if score_info is None:
            continue

        rows.append({
            "ID": pid,
            "case_type": mode,
            "baseline_risk": float(r["baseline_risk_recomputed"]),
            "time": r["time"] if "time" in r else np.nan,
            "status": r["status"] if "status" in r else np.nan,
            **score_info
        })

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out

    out = out.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def make_candidate_pairs(high_df, low_df, out_dir, top_pair_n=30):
    pair_rows = []

    for _, h in high_df.iterrows():
        for _, l in low_df.iterrows():
            # 两边都要有一定解释性
            pair_score = h["score"] + l["score"]

            # 如果一个高风险一个低风险都正负较丰富，额外加分
            balance_bonus = (
                min(h["n_pos_strong"], h["n_neg_strong"])
                + min(l["n_pos_strong"], l["n_neg_strong"])
            ) * 0.5

            pair_rows.append({
                "high_case_id": h["ID"],
                "low_case_id": l["ID"],
                "pair_score": pair_score + balance_bonus,
                "high_score": h["score"],
                "low_score": l["score"],
                "high_top_attributes": h["top_attributes"],
                "low_top_attributes": l["top_attributes"],
            })

    pair_df = pd.DataFrame(pair_rows).sort_values("pair_score", ascending=False).head(top_pair_n)
    pair_df.to_csv(os.path.join(out_dir, "candidate_case_pairs.csv"), index=False)

    # 同时把第一组最佳病例写成 selected_individual_cases.csv，方便直接给绘图脚本用
    if len(pair_df) > 0:
        best = pair_df.iloc[0]
        selected = pd.DataFrame([
            {"case_type": "high_risk_event", "ID": best["high_case_id"]},
            {"case_type": "low_risk_censored", "ID": best["low_case_id"]},
        ])
        selected.to_csv(os.path.join(out_dir, "selected_individual_cases_screened.csv"), index=False)

    return pair_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturb_path", type=str, required=True)
    parser.add_argument("--baseline_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--top_pool", type=int, default=60)
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--strong_threshold", type=float, default=0.05)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pert, base = load_data(args.perturb_path, args.baseline_path)

    high_df = screen_cases(
        pert=pert,
        base=base,
        mode="high",
        top_pool=args.top_pool,
        top_n=args.top_n,
        strong_threshold=args.strong_threshold,
    )

    low_df = screen_cases(
        pert=pert,
        base=base,
        mode="low",
        top_pool=args.top_pool,
        top_n=args.top_n,
        strong_threshold=args.strong_threshold,
    )

    high_out = os.path.join(args.out_dir, "candidate_high_risk_cases.csv")
    low_out = os.path.join(args.out_dir, "candidate_low_risk_cases.csv")

    high_df.to_csv(high_out, index=False)
    low_df.to_csv(low_out, index=False)

    pair_df = make_candidate_pairs(high_df, low_df, args.out_dir)

    print("=" * 100)
    print("Candidate high-risk cases:")
    print(high_df[["rank", "ID", "baseline_risk", "status", "score", "n_pos_strong", "n_neg_strong", "top_attributes"]].head(10).to_string(index=False))
    print("-" * 100)
    print("Candidate low-risk cases:")
    print(low_df[["rank", "ID", "baseline_risk", "status", "score", "n_pos_strong", "n_neg_strong", "top_attributes"]].head(10).to_string(index=False))
    print("-" * 100)
    print("Best candidate pairs:")
    print(pair_df[["high_case_id", "low_case_id", "pair_score"]].head(10).to_string(index=False))
    print("=" * 100)
    print("Saved:")
    print(high_out)
    print(low_out)
    print(os.path.join(args.out_dir, "candidate_case_pairs.csv"))
    print(os.path.join(args.out_dir, "selected_individual_cases_screened.csv"))
    print("=" * 100)


if __name__ == "__main__":
    main()