import os
import re
import glob
from pathlib import Path
import pandas as pd
import numpy as np

# ====== 闇€瑕佺粺璁＄殑鎮ｈ€?======
TARGET_IDS = ["P001", "P002", "P003", "P004"]

# ====== 鎸変綘鐨勮矾寰勮缃?======
clinical_path = "/path/to/clinical_table.xlsx"

# 鍘熷patch鐩綍锛岀粨鏋勪竴鑸槸锛歵iff_all_patch/case_id/core_id/x*_y*.jpg
patch_root = "/path/to/patch_images"

# 妯″瀷璁粌鐢ㄧ殑patch feature鐩綍
image_feature_root = "/path/to/patch_features"


def norm_id(x):
    """
    鐢ㄤ簬鍖归厤 P001 / P001_alt 杩欑ID宸紓銆?    涓嶆敼鍙樻渶鍚庡睍绀虹殑鍘熷ID锛屽彧鐢ㄤ簬鍖归厤銆?    """
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = s.replace(".0", "")
    s = s.replace(" ", "")
    if "-" in s:
        a, b = s.split("-", 1)
        a = a.lstrip("0") or "0"
        b = b.lstrip("0") or "0"
        return f"{a}-{b}"
    return s.lstrip("0") or "0"


def find_col(df, candidates):
    lower = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    for c in df.columns:
        cl = str(c).lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    return None


def read_clinical():
    if clinical_path.endswith(".csv"):
        df = pd.read_csv(clinical_path)
    else:
        df = pd.read_excel(clinical_path)

    id_col = find_col(df, ["ID", "patient_id", "case_id"])
    time_col = find_col(df, ["time", "survival_time", "follow", "follow_up"])
    status_col = find_col(df, ["status", "event", "PCSM"])

    if id_col is None:
        raise ValueError(f"Cannot find ID column. Current columns: {df.columns.tolist()}")
    if time_col is None:
        raise ValueError(f"Cannot find time column. Current columns: {df.columns.tolist()}")
    if status_col is None:
        raise ValueError(f"Cannot find status/event column. Current columns: {df.columns.tolist()}")

    df["_norm_id"] = df[id_col].map(norm_id)
    df["_raw_id"] = df[id_col].astype(str)
    df["_time"] = pd.to_numeric(df[time_col], errors="coerce")
    df["_status"] = pd.to_numeric(df[status_col], errors="coerce")

    return df, id_col, time_col, status_col


def infer_patch_count_from_entry(entry):
    """
    灏濊瘯浠?build_mmap_index_fullbag 杩斿洖鐨勭粨鏋勯噷鎺ㄦ柇patch鏁伴噺銆?    鍏煎 dict/list/tuple 绛変笉鍚屽啓娉曘€?    """
    if entry is None:
        return None

    if isinstance(entry, (int, np.integer)):
        return int(entry)

    if isinstance(entry, (list, tuple)):
        vals = [infer_patch_count_from_entry(x) for x in entry]
        vals = [v for v in vals if v is not None]
        return int(sum(vals)) if vals else None

    if isinstance(entry, dict):
        for k in ["n_patches", "num_patches", "patch_count", "count", "length", "n"]:
            if k in entry:
                try:
                    return int(entry[k])
                except Exception:
                    pass

        # 鏈変簺缁撴瀯鍙兘鎸塩ore瀛樺涓瓙dict
        vals = []
        for v in entry.values():
            vv = infer_patch_count_from_entry(v)
            if vv is not None:
                vals.append(vv)
        return int(sum(vals)) if vals else None

    return None


def count_patches_from_feature_index(target_id):
    """
    浼樺厛缁熻妯″瀷璁粌鐪熸鐢ㄥ埌鐨刦eature root涓殑patch鏁伴噺銆?    """
    try:
        from datasets.prostate_mmap_fullbag_surv_dataset import build_mmap_index_fullbag
        image_index = build_mmap_index_fullbag(image_feature_root)

        norm_target = norm_id(target_id)

        matched_key = None
        for k in image_index.keys():
            if norm_id(k) == norm_target:
                matched_key = k
                break

        if matched_key is None:
            return None

        entry = image_index[matched_key]
        cnt = infer_patch_count_from_entry(entry)
        return cnt
    except Exception as e:
        print(f"[Warning] feature index count failed for {target_id}: {e}")
        return None


def count_patches_from_raw_patch_dir(target_id):
    """
    濡傛灉feature root缁熻澶辫触锛屽垯浠庡師濮媝atch鍥剧墖鐩綍涓粺璁°€?    """
    root = Path(patch_root)
    if not root.exists():
        return None, None

    norm_target = norm_id(target_id)

    case_dir = None
    for d in root.iterdir():
        if d.is_dir() and norm_id(d.name) == norm_target:
            case_dir = d
            break

    if case_dir is None:
        return None, None

    img_exts = ["*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"]
    patch_files = []
    core_dirs = [d for d in case_dir.iterdir() if d.is_dir()]

    for core in core_dirs:
        for ext in img_exts:
            patch_files.extend(core.glob(ext))

    # 濡傛灉涓嶆槸 case/core 涓ゅ眰锛岃€屾槸鐩存帴鍦╟ase鐩綍涓?    if len(patch_files) == 0:
        for ext in img_exts:
            patch_files.extend(case_dir.glob(ext))

    return len(patch_files), len(core_dirs)


def main():
    cli_df, id_col, time_col, status_col = read_clinical()

    print("=" * 100)
    print("Clinical file:", clinical_path)
    print("ID column:", id_col)
    print("Time column:", time_col)
    print("Status column:", status_col)
    print("=" * 100)

    rows = []

    for pid in TARGET_IDS:
        n_pid = norm_id(pid)

        sub = cli_df[cli_df["_norm_id"] == n_pid].copy()
        if len(sub) == 0:
            print(f"[Missing clinical] {pid}")
            time_val = np.nan
            status_val = np.nan
            raw_id = pid
        else:
            row0 = sub.iloc[0]
            raw_id = row0["_raw_id"]
            time_val = row0["_time"]
            status_val = row0["_status"]

        feature_patch_count = count_patches_from_feature_index(pid)
        raw_patch_count, core_count = count_patches_from_raw_patch_dir(pid)

        if feature_patch_count is not None:
            patch_count = feature_patch_count
            patch_count_source = "feature_root"
        else:
            patch_count = raw_patch_count
            patch_count_source = "raw_patch_dir"

        rows.append({
            "display_id": pid,
            "matched_clinical_id": raw_id,
            "survival_time_months": time_val,
            "survival_time_years": time_val / 12 if pd.notna(time_val) else np.nan,
            "status": status_val,
            "patch_count": patch_count,
            "patch_count_source": patch_count_source,
            "raw_patch_count": raw_patch_count,
            "core_count": core_count,
        })

    out = pd.DataFrame(rows)

    print("\nSummary:")
    print(out.to_string(index=False))

    save_path = "./case_time_patch_count_for_attention_fig.csv"
    out.to_csv(save_path, index=False, encoding="utf-8-sig")
    print("\nSaved to:", save_path)

    print("\nText labels for figure:")
    for _, r in out.iterrows():
        st = "NA" if pd.isna(r["survival_time_months"]) else f'{r["survival_time_months"]:.2f} months'
        pc = "NA" if pd.isna(r["patch_count"]) else f'{int(r["patch_count"]):,}'
        print(f'{r["display_id"]}: Survival Time: {st}; Patch Count: {pc}')


if __name__ == "__main__":
    main()

