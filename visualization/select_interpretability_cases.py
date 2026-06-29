import os
import argparse
import pandas as pd
import numpy as np


def normalize_id(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--oof_path",
        type=str,
        required=True,
        help="Path to oof_predictions_all_folds.csv"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True
    )
    parser.add_argument(
        "--n_each",
        type=int,
        default=3,
        help="Number of cases for each group"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.oof_path)
    df["ID"] = df["ID"].map(normalize_id)

    required_cols = {"ID", "time", "status", "risk"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"OOF file must contain columns: {required_cols}, got {df.columns.tolist()}")

    # 用 risk 中位数切分高低风险
    risk_median = df["risk"].median()
    df["risk_group"] = np.where(df["risk"] >= risk_median, "high", "low")

    # -------------------------
    # 高风险 + 事件 + 短生存
    # -------------------------
    high_event = df[(df["risk_group"] == "high") & (df["status"] == 1)].copy()
    high_event = high_event.sort_values(["time", "risk"], ascending=[True, False]).reset_index(drop=True)
    high_event_selected = high_event.head(args.n_each).copy()
    high_event_selected["case_type"] = "high-risk_event_short-survival"

    # -------------------------
    # 低风险 + 删失 + 长随访
    # -------------------------
    low_censor = df[(df["risk_group"] == "low") & (df["status"] == 0)].copy()
    low_censor = low_censor.sort_values(["time", "risk"], ascending=[False, True]).reset_index(drop=True)
    low_censor_selected = low_censor.head(args.n_each).copy()
    low_censor_selected["case_type"] = "low-risk_censored_long-followup"

    # 合并
    selected = pd.concat([high_event_selected, low_censor_selected], axis=0, ignore_index=True)

    # 保存
    selected_csv = os.path.join(args.out_dir, "selected_interpretability_cases.csv")
    selected.to_csv(selected_csv, index=False)

    # 也单独输出两个表，方便你看
    high_csv = os.path.join(args.out_dir, "selected_high_risk_cases.csv")
    low_csv = os.path.join(args.out_dir, "selected_low_risk_cases.csv")
    high_event_selected.to_csv(high_csv, index=False)
    low_censor_selected.to_csv(low_csv, index=False)

    print("=" * 80)
    print(f"Risk median = {risk_median:.6f}")
    print("=" * 80)

    print("\n[Selected high-risk event cases]")
    print(high_event_selected[["ID", "time", "status", "risk", "fold", "case_type"]])

    print("\n[Selected low-risk censored cases]")
    print(low_censor_selected[["ID", "time", "status", "risk", "fold", "case_type"]])

    print("\nSaved files:")
    print(selected_csv)
    print(high_csv)
    print(low_csv)


if __name__ == "__main__":
    main()