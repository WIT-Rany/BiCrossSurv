# -*- coding: utf-8 -*-
import argparse
import subprocess
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--oof_csv", required=True)
    parser.add_argument("--feature_root", required=True)
    parser.add_argument("--ckpt_root", required=True)
    parser.add_argument("--clinical_xlsx", required=True)
    parser.add_argument("--cell_csv", required=True)
    parser.add_argument("--out_root", required=True)

    parser.add_argument("--id_col", default="ID")
    parser.add_argument("--fold_col", default="fold")
    parser.add_argument("--script", default="visualize_bicrosssurv_guided_attention.py")

    args = parser.parse_args()

    df = pd.read_csv(args.oof_csv)
    df[args.id_col] = df[args.id_col].astype(str).str.strip()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    success = 0
    failed = 0
    skipped = 0
    logs = []

    for _, row in df.iterrows():
        pid = str(row[args.id_col]).strip()

        if args.fold_col not in df.columns:
            raise ValueError(f"Fold column {args.fold_col} not found. Columns: {df.columns.tolist()}")

        fold = int(row[args.fold_col])

        out_dir = out_root / pid
        expected_csv = out_dir / f"{pid}_guided_patch_attention_scores.csv"

        if False and expected_csv.exists():
            print(f"[SKIP] {pid}: already exists")
            skipped += 1
            continue

        ckpt_path = Path(args.ckpt_root) / f"fold_{fold}" / "best_model.pt"

        if not ckpt_path.exists():
            print(f"[FAILED] {pid}: ckpt not found: {ckpt_path}")
            failed += 1
            logs.append({
                "ID": pid,
                "fold": fold,
                "status": "failed",
                "error": f"ckpt not found: {ckpt_path}",
            })
            continue

        cmd = [
            "python", args.script,
            "--patient_id", pid,
            "--fold_id", str(fold),
            "--feature_root", args.feature_root,
            "--ckpt_path", str(ckpt_path),
            "--clinical_path", args.clinical_xlsx,
            "--cell_feat_path", args.cell_csv,
            "--out_dir", str(out_dir),
        ]

        print("=" * 100)
        print(f"[RUN] patient: {pid} | fold: {fold}")
        print(" ".join(cmd))
        print("=" * 100)

        try:
            subprocess.run(cmd, check=True)
            success += 1
            logs.append({
                "ID": pid,
                "fold": fold,
                "status": "success",
                "out_csv": str(expected_csv),
            })
        except subprocess.CalledProcessError as e:
            print(f"[FAILED] {pid}: {e}")
            failed += 1
            logs.append({
                "ID": pid,
                "fold": fold,
                "status": "failed",
                "error": str(e),
            })

    log_df = pd.DataFrame(logs)
    log_df.to_csv(out_root / "batch_guided_attention_log.csv", index=False)

    print("\nBatch guided attention finished.")
    print(f"Success : {success}")
    print(f"Skipped : {skipped}")
    print(f"Failed  : {failed}")
    print(f"Log     : {out_root / 'batch_guided_attention_log.csv'}")


if __name__ == "__main__":
    main()
