import os
import glob
import pandas as pd
import numpy as np


ROOT = "/path/to/cellpose_patch_features"
SAVE_PATH = "/path/to/patient_cell_features.csv"


def normalize_id(x):
    return str(x).strip()


def numeric_only(df):
    cols = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

    rows = []

    # 閫掑綊鎵炬墍鏈?patch_cell_features.csv
    csv_files = glob.glob(
        os.path.join(ROOT, "**", "patch_cell_features.csv"),
        recursive=True
    )

    if len(csv_files) == 0:
        raise FileNotFoundError(f"No patch_cell_features.csv found under: {ROOT}")

    print(f"Found {len(csv_files)} csv files")

    patient_to_frames = {}

    for fp in csv_files:
        parts = fp.split(os.sep)

        # 鍋囪绗竴灞傜洰褰曞氨鏄梾浜篒D锛屾瘮濡?P008
        # .../tiff_all_patch_cellpose_features_h_final/P008/IIP008.../patch_cell_features.csv
        try:
            root_idx = parts.index(os.path.basename(ROOT))
            patient_id = normalize_id(parts[root_idx + 1])
        except Exception:
            print(f"Skip (cannot parse patient id): {fp}")
            continue

        try:
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"Skip read error: {fp} | {e}")
            continue

        if len(df) == 0:
            continue

        num_cols = numeric_only(df)
        if len(num_cols) == 0:
            print(f"Skip no numeric cols: {fp}")
            continue

        df = df[num_cols].copy()

        if patient_id not in patient_to_frames:
            patient_to_frames[patient_id] = []
        patient_to_frames[patient_id].append(df)

    print(f"Found {len(patient_to_frames)} patients with usable cell features")

    for pid, frames in patient_to_frames.items():
        df_all = pd.concat(frames, axis=0, ignore_index=True)

        feat = {"ID": pid}

        # 瀵规瘡涓暟鍊煎垪鍋氱粺璁¤仛鍚?        for col in df_all.columns:
            arr = pd.to_numeric(df_all[col], errors="coerce").dropna().values
            if len(arr) == 0:
                continue

            feat[f"{col}_mean"] = float(np.mean(arr))
            feat[f"{col}_std"] = float(np.std(arr))
            feat[f"{col}_median"] = float(np.median(arr))
            feat[f"{col}_min"] = float(np.min(arr))
            feat[f"{col}_max"] = float(np.max(arr))

        feat["n_cellpose_rows"] = len(df_all)
        rows.append(feat)

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values("ID").reset_index(drop=True)
    out_df.to_csv(SAVE_PATH, index=False)

    print(f"Saved to: {SAVE_PATH}")
    print("Shape:", out_df.shape)
    print(out_df.head())


if __name__ == "__main__":
    main()
