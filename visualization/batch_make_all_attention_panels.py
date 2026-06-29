# -*- coding: utf-8 -*-
import argparse
import shutil
from pathlib import Path

import pandas as pd

from make_case_interpretability_panel import (
    choose_wsi_file,
    open_slide,
    detect_xy_columns,
    detect_score_columns,
    build_patch_bbox,
    read_crop_thumbnail,
    make_overlay_image,
    build_panel,
)


def find_guided_csvs(attn_root: Path):
    """
    鏌ユ壘鎵€鏈夋偅鑰呯殑 guided attention CSV銆?    鏀寔缁撴瀯锛?    attention_review/case_csvs/P001/P001_guided_patch_attention_scores.csv
    """
    csvs = sorted(attn_root.rglob("*_guided_patch_attention_scores.csv"))
    return csvs


def infer_patient_id_from_csv(csv_path: Path):
    name = csv_path.name
    return name.replace("_guided_patch_attention_scores.csv", "")


def load_risk_table(risk_csv: Path, id_col=None, risk_col=None):
    df = pd.read_csv(risk_csv)

    if id_col is None:
        for c in ["ID", "id", "patient_id", "Patient_ID", "case_id"]:
            if c in df.columns:
                id_col = c
                break

    if risk_col is None:
        candidates = [
            "risk",
            "risk_score",
            "pred_risk",
            "prediction",
            "pred",
            "score",
            "hazard",
            "BiCrossSurv",
        ]
        for c in candidates:
            if c in df.columns:
                risk_col = c
                break

    if id_col is None:
        raise ValueError(f"Cannot identify patient ID column in {risk_csv}. Columns: {df.columns.tolist()}")

    if risk_col is None:
        raise ValueError(f"Cannot identify risk score column in {risk_csv}. Columns: {df.columns.tolist()}")

    df[id_col] = df[id_col].astype(str).str.strip()
    return df, id_col, risk_col


def export_two_heatmaps(
    patient_id,
    wsi_path,
    guided_csv,
    out_dir,
    patch_size=256,
):
    """
    鍗曠嫭杈撳嚭涓や釜 attention heatmap锛?    1. clinical-guided pathology attention
    2. cell-guided pathology attention
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(guided_csv)
    x_col, y_col = detect_xy_columns(df)
    clinical_col, cell_col, _ = detect_score_columns(df)

    slide = open_slide(str(wsi_path))
    slide_w, slide_h = slide.dimensions

    bbox = build_patch_bbox(
        df=df,
        x_col=x_col,
        y_col=y_col,
        patch_size=patch_size,
        slide_w=slide_w,
        slide_h=slide_h,
        pad_patches=4,
    )

    wsi_crop, _, _ = read_crop_thumbnail(
        slide,
        bbox,
        max_panel_width=1600,
        max_panel_height=1000,
    )

    clinical_overlay = make_overlay_image(
        base_img=wsi_crop,
        df=df,
        x_col=x_col,
        y_col=y_col,
        score_col=clinical_col,
        bbox=bbox,
        patch_size=patch_size,
        alpha=0.45,
        cmap_name="jet",
    )

    cell_overlay = make_overlay_image(
        base_img=wsi_crop,
        df=df,
        x_col=x_col,
        y_col=y_col,
        score_col=cell_col,
        bbox=bbox,
        patch_size=patch_size,
        alpha=0.45,
        cmap_name="jet",
    )

    wsi_crop.save(out_dir / f"{patient_id}_whole_slide_crop.png")
    clinical_overlay.save(out_dir / f"{patient_id}_clinical_guided_heatmap.png")
    cell_overlay.save(out_dir / f"{patient_id}_cell_guided_heatmap.png")

    slide.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--tiff_root", type=str, required=True)
    parser.add_argument("--attn_root", type=str, required=True)
    parser.add_argument("--risk_csv", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)

    parser.add_argument("--id_col", type=str, default=None)
    parser.add_argument("--risk_col", type=str, default=None)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--cutoff", type=float, default=None)

    args = parser.parse_args()

    tiff_root = Path(args.tiff_root)
    attn_root = Path(args.attn_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    risk_df, id_col, risk_col = load_risk_table(
        Path(args.risk_csv),
        id_col=args.id_col,
        risk_col=args.risk_col,
    )

    risk_df[id_col] = risk_df[id_col].astype(str).str.strip()
    risk_map = dict(zip(risk_df[id_col], risk_df[risk_col]))

    cutoff = args.cutoff
    if cutoff is None:
        cutoff = risk_df[risk_col].median()

    print("=" * 100)
    print(f"Risk CSV : {args.risk_csv}")
    print(f"ID col   : {id_col}")
    print(f"Risk col : {risk_col}")
    print(f"Cutoff   : {cutoff}")
    print("=" * 100)

    csvs = find_guided_csvs(attn_root)
    print(f"[INFO] Found {len(csvs)} guided attention CSV files.")

    success = 0
    skipped = 0
    failed = 0

    log_rows = []

    for csv_path in csvs:
        patient_id = infer_patient_id_from_csv(csv_path)

        if patient_id not in risk_map:
            print(f"[SKIP] {patient_id}: not found in risk CSV")
            skipped += 1
            continue

        risk_score = float(risk_map[patient_id])
        risk_group = "high_risk" if risk_score >= cutoff else "low_risk"

        case_dir = tiff_root / patient_id
        if not case_dir.exists():
            print(f"[SKIP] {patient_id}: WSI directory not found: {case_dir}")
            skipped += 1
            continue

        try:
            wsi_path = choose_wsi_file(case_dir)

            patient_out_dir = out_root / risk_group / patient_id
            patient_out_dir.mkdir(parents=True, exist_ok=True)

            panel_out = patient_out_dir / f"{patient_id}_interpretability_panel.png"

            print("-" * 100)
            print(f"[RUN] Patient   : {patient_id}")
            print(f"      Risk      : {risk_score:.6f}")
            print(f"      Group     : {risk_group}")
            print(f"      WSI       : {wsi_path}")
            print(f"      CSV       : {csv_path}")
            print(f"      Output    : {patient_out_dir}")

            build_panel(
                patient_id=patient_id,
                wsi_path=wsi_path,
                guided_csv=csv_path,
                out_path=panel_out,
                patch_size=args.patch_size,
                top_k=args.top_k,
            )

            export_two_heatmaps(
                patient_id=patient_id,
                wsi_path=wsi_path,
                guided_csv=csv_path,
                out_dir=patient_out_dir,
                patch_size=args.patch_size,
            )

            # 椤烘墜澶嶅埗鍘熷 attention CSV锛屾柟渚垮悗闈㈣拷婧?            shutil.copy2(csv_path, patient_out_dir / csv_path.name)

            log_rows.append({
                "patient_id": patient_id,
                "risk_score": risk_score,
                "risk_group": risk_group,
                "wsi_path": str(wsi_path),
                "guided_csv": str(csv_path),
                "panel": str(panel_out),
                "clinical_heatmap": str(patient_out_dir / f"{patient_id}_clinical_guided_heatmap.png"),
                "cell_heatmap": str(patient_out_dir / f"{patient_id}_cell_guided_heatmap.png"),
            })

            success += 1

        except Exception as e:
            print(f"[FAILED] {patient_id}: {repr(e)}")
            failed += 1
            log_rows.append({
                "patient_id": patient_id,
                "risk_score": risk_score,
                "risk_group": risk_group,
                "error": repr(e),
            })

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(out_root / "batch_attention_panel_log.csv", index=False)

    print("\n" + "=" * 100)
    print("Batch finished.")
    print(f"Success : {success}")
    print(f"Skipped : {skipped}")
    print(f"Failed  : {failed}")
    print(f"Log     : {out_root / 'batch_attention_panel_log.csv'}")
    print("=" * 100)


if __name__ == "__main__":
    main()

