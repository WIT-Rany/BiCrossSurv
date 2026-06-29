import os
import json
import glob
import pandas as pd
import numpy as np


CLINICAL_PATH = "/path/to/project_root/attention_code/file/os_based_merge_pMMR.clean.matched.xlsx"
CELL_PATH = "/path/to/patient_cell_features.csv"
IMAGE_ROOT = "/path/to/patch_features"
SAVE_DIR = "outcome/debug_align"


def normalize_id(x):
    s = str(x).strip()
    s = s.replace("鈥?, "-").replace("_", "-")
    return s


def map_t_stage(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower()
    stage_map = {
        "1": 1.0, "1a": 1.1, "1b": 1.2, "1c": 1.3,
        "2": 2.0, "2a": 2.1, "2b": 2.2, "2c": 2.3,
        "3": 3.0, "3a": 3.1, "3b": 3.2,
        "4": 4.0
    }
    return stage_map.get(x, np.nan)


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported table format: {path}")


def scan_image_feature_root(image_root):
    """
    鎵弿浣犺繖涓洰褰?
    tiff_all_patch_features_ssl/
      P008/
        IIP008 3 1_榛樿_Extended/
          features_resnet50_fp16.mmap
          coords.int32.npy
          meta.json

    浠ョ涓€灞傜洰褰曞悕浣滀负鎮ｈ€?ID
    """
    patient_rows = []
    slide_rows = []

    patient_dirs = [
        os.path.join(image_root, d)
        for d in os.listdir(image_root)
        if os.path.isdir(os.path.join(image_root, d))
    ]

    for pdir in sorted(patient_dirs):
        patient_id = normalize_id(os.path.basename(pdir))

        slide_dirs = []
        for root, dirs, files in os.walk(pdir):
            if "features_resnet50_fp16.mmap" in files:
                slide_dirs.append(root)

        if len(slide_dirs) == 0:
            continue

        n_slides = 0
        total_patches = 0
        feat_dim_set = set()

        for sdir in sorted(slide_dirs):
            n_slides += 1
            meta_path = os.path.join(sdir, "meta.json")

            n_patches = None
            feat_dim = None
            meta_obj = {}

            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta_obj = json.load(f)
                except Exception:
                    meta_obj = {}

            # 灏濊瘯澶氱甯歌瀛楁鍚?            if isinstance(meta_obj, dict):
                if "shape" in meta_obj and isinstance(meta_obj["shape"], (list, tuple)) and len(meta_obj["shape"]) == 2:
                    n_patches = meta_obj["shape"][0]
                    feat_dim = meta_obj["shape"][1]
                if n_patches is None:
                    n_patches = meta_obj.get("n_patches", meta_obj.get("num_patches", None))
                if feat_dim is None:
                    feat_dim = meta_obj.get("feat_dim", meta_obj.get("feature_dim", None))

            if n_patches is None:
                n_patches = 0
            if feat_dim is not None:
                feat_dim_set.add(feat_dim)

            total_patches += int(n_patches)

            slide_rows.append({
                "ID": patient_id,
                "slide_dir": sdir,
                "n_patches": n_patches,
                "feat_dim": feat_dim,
            })

        patient_rows.append({
            "ID": patient_id,
            "n_slides": n_slides,
            "n_patches_total": total_patches,
            "feat_dim_candidates": ",".join(map(str, sorted(feat_dim_set))) if len(feat_dim_set) > 0 else "",
        })

    patient_df = pd.DataFrame(patient_rows)
    slide_df = pd.DataFrame(slide_rows)
    return patient_df, slide_df


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 80)
    print("1) Read clinical table")
    cli_df = read_table(CLINICAL_PATH)
    cli_df["ID"] = cli_df["ID"].map(normalize_id)

    # 涓村簥鍒楀鐞嗭細浣犵幇鍦ㄦ槸 Age锛屼笉鏄?骞撮緞
    if "Age" in cli_df.columns:
        cli_df["age_num"] = pd.to_numeric(cli_df["Age"], errors="coerce")
    elif "骞撮緞" in cli_df.columns:
        cli_df["age_num"] = pd.to_numeric(cli_df["骞撮緞"], errors="coerce")
    else:
        cli_df["age_num"] = np.nan

    if "T" in cli_df.columns:
        cli_df["T_num"] = cli_df["T"].map(map_t_stage)
    else:
        cli_df["T_num"] = np.nan

    if "N" in cli_df.columns:
        cli_df["N_num"] = pd.to_numeric(cli_df["N"], errors="coerce")
    else:
        cli_df["N_num"] = np.nan

    if "M" in cli_df.columns:
        cli_df["M_num"] = pd.to_numeric(cli_df["M"], errors="coerce")
    else:
        cli_df["M_num"] = np.nan

    if "Gleason" in cli_df.columns:
        cli_df["gleason_num"] = pd.to_numeric(cli_df["Gleason"], errors="coerce")
    else:
        cli_df["gleason_num"] = np.nan

    print("Clinical rows:", len(cli_df))
    print("Clinical unique patients:", cli_df["ID"].nunique())

    print("=" * 80)
    print("2) Read cell feature table")
    cell_df = read_table(CELL_PATH)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    cell_num_cols = [c for c in cell_df.columns if c != "ID"]

    # 濡傛灉鏈夐噸澶?ID锛屽仛鍧囧€艰仛鍚?    if cell_df["ID"].duplicated().any():
        cell_df = cell_df.groupby("ID", as_index=False)[cell_num_cols].mean()

    print("Cell rows:", len(cell_df))
    print("Cell unique patients:", cell_df["ID"].nunique())
    print("Cell feature dims:", len([c for c in cell_df.columns if c != "ID"]))

    print("=" * 80)
    print("3) Scan image feature root")
    img_patient_df, img_slide_df = scan_image_feature_root(IMAGE_ROOT)

    print("Image patient rows:", len(img_patient_df))
    print("Image unique patients:", img_patient_df["ID"].nunique())
    if len(img_patient_df) > 0:
        print(img_patient_df.head())

    print("=" * 80)
    print("4) Set intersection")
    cli_ids = set(cli_df["ID"].unique())
    cell_ids = set(cell_df["ID"].unique())
    img_ids = set(img_patient_df["ID"].unique())

    print("Clinical only count:", len(cli_ids))
    print("Cell only count:", len(cell_ids))
    print("Image only count:", len(img_ids))

    print("Clinical 鈭?Cell:", len(cli_ids & cell_ids))
    print("Clinical 鈭?Image:", len(cli_ids & img_ids))
    print("Cell 鈭?Image:", len(cell_ids & img_ids))
    print("Clinical 鈭?Cell 鈭?Image:", len(cli_ids & cell_ids & img_ids))

    print("\nExamples missing in image but in clinical:")
    print(sorted(list(cli_ids - img_ids))[:20])

    print("\nExamples missing in cell but in clinical:")
    print(sorted(list(cli_ids - cell_ids))[:20])

    print("=" * 80)
    print("5) Merge all three")
    merged = cli_df.merge(cell_df, on="ID", how="inner")
    print("After cli-cell merge:", len(merged), "rows | unique patients:", merged["ID"].nunique())

    merged = merged.merge(img_patient_df[["ID", "n_slides", "n_patches_total", "feat_dim_candidates"]], on="ID", how="inner")
    print("After cli-cell-image merge:", len(merged), "rows | unique patients:", merged["ID"].nunique())

    cli_cols = ["age_num", "T_num", "N_num", "M_num", "gleason_num"]
    cell_cols = [c for c in cell_df.columns if c != "ID"]

    required_cols = ["time", "status"] + cli_cols + cell_cols
    missing_cols = [c for c in required_cols if c not in merged.columns]
    if len(missing_cols) > 0:
        print("Missing required cols:", missing_cols)
        return

    print("=" * 80)
    print("6) Missing value statistics before dropna")
    na_stats = merged[required_cols].isna().sum().sort_values(ascending=False)
    print(na_stats.head(30))

    clean_df = merged.dropna(subset=required_cols).reset_index(drop=True)

    print("=" * 80)
    print("7) Final clean cohort")
    print("Final usable patients:", clean_df["ID"].nunique())
    print("Final usable rows:", len(clean_df))

    # 淇濆瓨璋冭瘯杈撳嚭
    cli_df.to_csv(os.path.join(SAVE_DIR, "clinical_debug.csv"), index=False)
    cell_df.to_csv(os.path.join(SAVE_DIR, "cell_debug.csv"), index=False)
    img_patient_df.to_csv(os.path.join(SAVE_DIR, "image_patient_debug.csv"), index=False)
    img_slide_df.to_csv(os.path.join(SAVE_DIR, "image_slide_debug.csv"), index=False)
    merged.to_csv(os.path.join(SAVE_DIR, "merged_before_dropna.csv"), index=False)
    clean_df.to_csv(os.path.join(SAVE_DIR, "merged_after_dropna.csv"), index=False)

    with open(os.path.join(SAVE_DIR, "intersection_ids.txt"), "w", encoding="utf-8") as f:
        for pid in sorted(list(cli_ids & cell_ids & img_ids)):
            f.write(pid + "\n")

    print("\nSaved debug files to:", SAVE_DIR)


if __name__ == "__main__":
    main()
