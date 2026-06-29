# import os
# import argparse
# from pathlib import Path

# import numpy as np
# import pandas as pd
# from PIL import Image
# import matplotlib.pyplot as plt
# from matplotlib import cm
# from matplotlib.gridspec import GridSpec

# Image.MAX_IMAGE_PIXELS = None


# # =========================================================
# # 1. 鎵惧浘鍍忚矾寰?# # =========================================================
# def find_case_images(tiff_root, patient_id):
#     """
#     浼樺厛浣跨敤姣忎釜鎮ｈ€呯洰褰曚笅鏂囦欢鏈€澶х殑 *_榛樿_Extended.tif 浣滀负鐪熸鐥呯悊鍥?#     Preview_Image.tif 浠呬綔涓哄厹搴?#     """
#     case_dir = Path(tiff_root) / patient_id
#     if not case_dir.exists():
#         raise FileNotFoundError(f"Case directory not found: {case_dir}")

#     extended = sorted(
#         case_dir.glob("*_榛樿_Extended.tif"),
#         key=lambda p: p.stat().st_size,
#         reverse=True
#     )
#     preview = sorted(
#         case_dir.glob("*_Preview_Image.tif"),
#         key=lambda p: p.stat().st_size,
#         reverse=True
#     )

#     if len(extended) == 0:
#         raise FileNotFoundError(f"No '*_榛樿_Extended.tif' found in {case_dir}")

#     wsi_path = str(extended[0])
#     preview_path = str(preview[0]) if len(preview) > 0 else None
#     return wsi_path, preview_path


# # =========================================================
# # 2. 璇诲彇鐪熸鐢ㄤ簬灞曠ず鐨勭缉鐣ュ浘
# # =========================================================
# def load_display_thumbnail(preview_path=None, wsi_path=None, max_side=1800):
#     """
#     浼樺厛浣跨敤鐪熸鐨勫師濮嬬梾鐞嗗浘锛?_榛樿_Extended.tif锛夌敓鎴愮缉鐣ュ浘
#     Preview_Image.tif 浠呬綔涓哄厹搴?#     """
#     if wsi_path is not None and os.path.exists(wsi_path):
#         img = Image.open(wsi_path).convert("RGB")
#         img.thumbnail((max_side, max_side))
#         return img

#     if preview_path is not None and os.path.exists(preview_path):
#         img = Image.open(preview_path).convert("RGB")
#         img.thumbnail((max_side, max_side))
#         return img

#     raise ValueError("Neither valid wsi_path nor preview_path was provided.")


# def get_image_size(image_path):
#     img = Image.open(image_path)
#     return img.size  # (W, H)


# # =========================================================
# # 3. attention overlay
# # =========================================================
# def normalize_to_unit(scores):
#     s = np.asarray(scores, dtype=np.float32)
#     if len(s) == 0:
#         return s
#     mn, mx = np.nanmin(s), np.nanmax(s)
#     if mx - mn < 1e-12:
#         return np.zeros_like(s, dtype=np.float32)
#     return (s - mn) / (mx - mn)


# def overlay_attention_on_thumbnail(
#     thumb_img,
#     original_size,
#     coords,
#     scores,
#     patch_size=256,
#     cmap_name="turbo",
#     alpha_base=0.12,
#     alpha_scale=0.62,
# ):
#     """
#     鍦?thumbnail 涓婂彔鍔?patch attention 鐭╁舰鐑浘
#     coords: [N,2]锛岄粯璁よ涓哄師鍥?level-0 宸︿笂瑙掑潗鏍?#     scores: [N]
#     """
#     thumb = np.array(thumb_img).astype(np.uint8)
#     Ht, Wt = thumb.shape[:2]
#     Wo, Ho = original_size

#     sx = Wt / float(Wo)
#     sy = Ht / float(Ho)

#     scores01 = normalize_to_unit(scores)
#     cmap = cm.get_cmap(cmap_name)

#     overlay = thumb.astype(np.float32).copy()

#     for (x, y), s in zip(coords, scores01):
#         x1 = int(round(x * sx))
#         y1 = int(round(y * sy))
#         x2 = int(round((x + patch_size) * sx))
#         y2 = int(round((y + patch_size) * sy))

#         x1 = max(0, min(Wt - 1, x1))
#         y1 = max(0, min(Ht - 1, y1))
#         x2 = max(x1 + 1, min(Wt, x2))
#         y2 = max(y1 + 1, min(Ht, y2))

#         color = np.array(cmap(float(s))[:3]) * 255.0
#         alpha = alpha_base + alpha_scale * float(s)

#         overlay[y1:y2, x1:x2, :] = (
#             (1.0 - alpha) * overlay[y1:y2, x1:x2, :] + alpha * color
#         )

#     return np.clip(overlay, 0, 255).astype(np.uint8)


# # =========================================================
# # 4. patch 缁勭粐鍚噺杩囨护
# # =========================================================
# def is_informative_patch(patch_img, white_thresh=235, min_tissue_ratio=0.10):
#     """
#     鍒ゆ柇涓€涓?patch 鏄惁鍖呭惈瓒冲缁勭粐
#     white_thresh: 楂樹簬璇ョ伆搴﹂槇鍊艰涓鸿儗鏅?#     min_tissue_ratio: 鏈€灏戠粍缁囧崰姣?#     """
#     arr = np.array(patch_img).astype(np.uint8)

#     if arr.ndim == 2:
#         arr = np.stack([arr] * 3, axis=-1)

#     gray = arr.mean(axis=2)
#     tissue_mask = gray < white_thresh
#     tissue_ratio = tissue_mask.mean()

#     return tissue_ratio >= min_tissue_ratio


# # =========================================================
# # 5. 浠庣湡姝ｇ殑鐥呯悊鍥捐 patch
# # =========================================================
# def crop_patch_from_wsi(wsi_path, x, y, patch_size=256, out_size=180):
#     img = Image.open(wsi_path).convert("RGB")
#     patch = img.crop((int(x), int(y), int(x + patch_size), int(y + patch_size)))
#     patch = patch.resize((out_size, out_size))
#     return patch


# # =========================================================
# # 6. 閫?top patches锛堝姞缁勭粐杩囨护 + 绌洪棿鍒嗘暎锛?# # =========================================================
# def select_diverse_top_patches(
#     df,
#     score_col,
#     wsi_path,
#     k=5,
#     min_dist=384,
#     patch_size=256,
#     white_thresh=235,
#     min_tissue_ratio=0.10
# ):
#     """
#     鎸?score_col 鎺掑簭鍚庯紝閫夌┖闂翠笂灏介噺鍒嗘暎銆佷笖鍏锋湁瓒冲缁勭粐鍚噺鐨?top-k patch
#     """
#     df = df.sort_values(score_col, ascending=False).reset_index(drop=True)

#     selected_rows = []
#     selected_xy = []

#     for _, row in df.iterrows():
#         x, y = float(row["x"]), float(row["y"])

#         ok_dist = True
#         for sx, sy in selected_xy:
#             if np.hypot(x - sx, y - sy) < min_dist:
#                 ok_dist = False
#                 break
#         if not ok_dist:
#             continue

#         patch_img = crop_patch_from_wsi(
#             wsi_path=wsi_path,
#             x=x,
#             y=y,
#             patch_size=patch_size,
#             out_size=180
#         )

#         if not is_informative_patch(
#             patch_img,
#             white_thresh=white_thresh,
#             min_tissue_ratio=min_tissue_ratio
#         ):
#             continue

#         selected_rows.append(row)
#         selected_xy.append((x, y))

#         if len(selected_rows) >= k:
#             break

#     # 濡傛灉涓ユ牸绛涢€夊悗杩樹笉澶?k 涓紝灏辨斁瀹借窛绂荤害鏉燂紝浣嗕粛淇濈暀缁勭粐杩囨护
#     if len(selected_rows) < k:
#         selected_set = {(float(r["x"]), float(r["y"])) for r in selected_rows}

#         for _, row in df.iterrows():
#             x, y = float(row["x"]), float(row["y"])
#             xy = (x, y)
#             if xy in selected_set:
#                 continue

#             patch_img = crop_patch_from_wsi(
#                 wsi_path=wsi_path,
#                 x=x,
#                 y=y,
#                 patch_size=patch_size,
#                 out_size=180
#             )

#             if not is_informative_patch(
#                 patch_img,
#                 white_thresh=white_thresh,
#                 min_tissue_ratio=min_tissue_ratio
#             ):
#                 continue

#             selected_rows.append(row)
#             selected_set.add(xy)

#             if len(selected_rows) >= k:
#                 break

#     return pd.DataFrame(selected_rows)


# # =========================================================
# # 7. 鐢绘渶缁?panel
# # =========================================================
# def make_panel(
#     patient_id,
#     wsi_path,
#     preview_path,
#     guided_csv_path,
#     out_path,
#     patch_size=256,
#     top_k=5,
# ):
#     df = pd.read_csv(guided_csv_path)

#     required_cols = {
#         "x", "y",
#         "clinical_guided_pathology_attention",
#         "cell_guided_pathology_attention",
#         "clinical_guided_percentile",
#         "cell_guided_percentile",
#     }
#     if not required_cols.issubset(df.columns):
#         raise ValueError(
#             f"CSV missing required cols.\nNeed: {required_cols}\nGot: {df.columns.tolist()}"
#         )

#     coords = df[["x", "y"]].values.astype(np.float32)

#     # 缁熶竴鐢ㄧ湡姝ｇ殑鍘熷鐥呯悊鍥剧敓鎴愮缉鐣ュ浘
#     thumb = load_display_thumbnail(
#         preview_path=preview_path,
#         wsi_path=wsi_path,
#         max_side=1800
#     )
#     original_size = get_image_size(wsi_path)

#     cli_overlay = overlay_attention_on_thumbnail(
#         thumb_img=thumb,
#         original_size=original_size,
#         coords=coords,
#         scores=df["clinical_guided_percentile"].values,
#         patch_size=patch_size,
#         cmap_name="turbo"
#     )

#     cell_overlay = overlay_attention_on_thumbnail(
#         thumb_img=thumb,
#         original_size=original_size,
#         coords=coords,
#         scores=df["cell_guided_percentile"].values,
#         patch_size=patch_size,
#         cmap_name="turbo"
#     )

#     cli_top = select_diverse_top_patches(
#         df=df,
#         score_col="clinical_guided_pathology_attention",
#         wsi_path=wsi_path,
#         k=top_k,
#         min_dist=patch_size * 1.5,
#         patch_size=patch_size,
#         white_thresh=235,
#         min_tissue_ratio=0.10
#     )

#     cell_top = select_diverse_top_patches(
#         df=df,
#         score_col="cell_guided_pathology_attention",
#         wsi_path=wsi_path,
#         k=top_k,
#         min_dist=patch_size * 1.5,
#         patch_size=patch_size,
#         white_thresh=235,
#         min_tissue_ratio=0.10
#     )

#     cli_patches = []
#     for _, row in cli_top.iterrows():
#         cli_patches.append(
#             crop_patch_from_wsi(
#                 wsi_path=wsi_path,
#                 x=row["x"],
#                 y=row["y"],
#                 patch_size=patch_size,
#                 out_size=180
#             )
#         )

#     cell_patches = []
#     for _, row in cell_top.iterrows():
#         cell_patches.append(
#             crop_patch_from_wsi(
#                 wsi_path=wsi_path,
#                 x=row["x"],
#                 y=row["y"],
#                 patch_size=patch_size,
#                 out_size=180
#             )
#         )

#     # ==========================
#     # 鐢诲浘
#     # ==========================
#     fig = plt.figure(figsize=(18, 10), constrained_layout=True)
#     gs = GridSpec(
#         2, 3,
#         figure=fig,
#         height_ratios=[3.3, 1.9],
#         width_ratios=[1, 1, 1]
#     )

#     ax0 = fig.add_subplot(gs[0, 0])
#     ax1 = fig.add_subplot(gs[0, 1])
#     ax2 = fig.add_subplot(gs[0, 2])

#     ax0.imshow(thumb)
#     ax0.set_title(f"{patient_id} | Whole-slide image", fontsize=16)
#     ax0.axis("off")

#     ax1.imshow(cli_overlay)
#     ax1.set_title(f"{patient_id} | Clinical-guided pathology attention", fontsize=16)
#     ax1.axis("off")

#     ax2.imshow(cell_overlay)
#     ax2.set_title(f"{patient_id} | Morphology-guided pathology attention", fontsize=16)
#     ax2.axis("off")

#     sub_left = fig.add_subplot(gs[1, 0])
#     sub_left.axis("off")
#     sub_left.text(
#         0.02, 0.95,
#         f"Patient ID: {patient_id}\nPatch size: {patch_size} 脳 {patch_size}\nTop patches: {top_k}",
#         va="top", ha="left", fontsize=14
#     )

#     cli_grid = gs[1, 1].subgridspec(1, top_k, wspace=0.05)
#     for i in range(top_k):
#         ax = fig.add_subplot(cli_grid[0, i])
#         if i < len(cli_patches):
#             ax.imshow(cli_patches[i])
#         else:
#             ax.imshow(np.ones((180, 180, 3), dtype=np.uint8) * 255)
#         ax.set_title(f"Top {i+1}", fontsize=10)
#         ax.axis("off")

#     cell_grid = gs[1, 2].subgridspec(1, top_k, wspace=0.05)
#     for i in range(top_k):
#         ax = fig.add_subplot(cell_grid[0, i])
#         if i < len(cell_patches):
#             ax.imshow(cell_patches[i])
#         else:
#             ax.imshow(np.ones((180, 180, 3), dtype=np.uint8) * 255)
#         ax.set_title(f"Top {i+1}", fontsize=10)
#         ax.axis("off")

#     fig.text(0.50, 0.36, "Top 5 clinical-guided patches", ha="center", va="bottom", fontsize=14)
#     fig.text(0.83, 0.36, "Top 5 morphology-guided patches", ha="center", va="bottom", fontsize=14)

#     fig.savefig(out_path, dpi=300, bbox_inches="tight")
#     plt.close(fig)


# # =========================================================
# # 8. 涓荤▼搴?# # =========================================================
# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--patient_id", type=str, required=True)
#     parser.add_argument(
#         "--tiff_root",
#         type=str,
#         default="/path/to/wsi_tiles"
#     )
#     parser.add_argument(
#         "--guided_csv",
#         type=str,
#         required=True
#     )
#     parser.add_argument(
#         "--out_path",
#         type=str,
#         required=True
#     )
#     parser.add_argument(
#         "--patch_size",
#         type=int,
#         default=256
#     )
#     parser.add_argument(
#         "--top_k",
#         type=int,
#         default=5
#     )
#     args = parser.parse_args()

#     wsi_path, preview_path = find_case_images(args.tiff_root, args.patient_id)

#     print("=" * 80)
#     print(f"Patient ID   : {args.patient_id}")
#     print(f"WSI path     : {wsi_path}")
#     print(f"Preview path : {preview_path}")
#     print(f"Guided CSV   : {args.guided_csv}")
#     print(f"Output path  : {args.out_path}")
#     print("=" * 80)

#     os.makedirs(os.path.dirname(args.out_path), exist_ok=True)

#     make_panel(
#         patient_id=args.patient_id,
#         wsi_path=wsi_path,
#         preview_path=preview_path,
#         guided_csv_path=args.guided_csv,
#         out_path=args.out_path,
#         patch_size=args.patch_size,
#         top_k=args.top_k,
#     )

#     print("\nDone.")
#     print(f"Saved panel to: {args.out_path}")


# if __name__ == "__main__":
#     main()


# -*- coding: utf-8 -*-
"""
make_case_interpretability_panel.py

鍔熻兘锛?1) 鑷姩閫夋嫨鎮ｈ€呯洰褰曚笅鐪熸鐨勫師濮?WSI锛堜紭鍏堚€滈粯璁?Extended鈥濓紝閬垮紑 Preview / LabelArea锛?2) 浠?guided attention CSV 璇诲彇 patch 鍧愭爣鍜?clinical/cell guided 鍒嗘暟
3) 鏍规嵁 patch 鍧愭爣鑷姩瑁佸壀缁勭粐鍖哄煙锛堥伩鍏嶆暣寮犺秴澶у垏鐗囨樉绀哄鑷寸粍缁囧緢灏忥級
4) 鐢熸垚涓夊垪 panel锛?   Whole-slide image | Clinical-guided pathology attention | Morphology-guided pathology attention
5) 姣忎釜 guided heatmap 涓嬫柟闄?top-k patch

绀轰緥锛?python make_case_interpretability_panel.py \
  --patient_id P001 \
  --tiff_root /path/to/wsi_tiles \
  --guided_csv outcome/guided_attention_vis/P001_fold2/P001_guided_patch_attention_scores.csv \
  --out_path outcome/final_interpretability_panels/P001_panel.png \
  --patch_size 256 \
  --top_k 5
"""

import os
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

try:
    import openslide
except Exception:
    openslide = None


# =========================
# 鍩虹宸ュ叿
# =========================
def ensure_openslide():
    if openslide is None:
        raise ImportError(
            "鏈娴嬪埌 openslide-python銆傝鍏堝畨瑁?openslide-python锛屽苟纭繚绯荤粺涓湁 openslide 搴撱€?
        )


def choose_wsi_file(case_dir: Path) -> Path:
    """
    鑷姩閫夋嫨鎮ｈ€呯洰褰曚腑鐨勭湡姝?WSI锛?    1) 浼樺厛鍖呭惈 '榛樿' / 'extended'
    2) 灏介噺閬垮紑 preview / labelarea
    3) 鍚屼紭鍏堢骇涓嬮€夋枃浠舵渶澶х殑
    """
    cands = list(case_dir.glob("*.tif")) + list(case_dir.glob("*.tiff"))
    if len(cands) == 0:
        raise FileNotFoundError(f"鍦ㄧ洰褰曚腑鏈壘鍒?tif/tiff 鏂囦欢: {case_dir}")

    def rank_file(p: Path):
        name = p.name.lower()
        is_preview = ("preview" in name)
        is_label = ("labelarea" in name)
        has_default = ("榛樿" in p.name) or ("extended" in name) or ("default" in name)

        if has_default:
            pri = 2
        elif (not is_preview) and (not is_label):
            pri = 1
        else:
            pri = 0

        return (pri, p.stat().st_size)

    cands = sorted(cands, key=rank_file, reverse=True)
    return cands[0]


def find_best_column(columns, exact_list=None, contain_list=None, exclude_list=None):
    exact_list = exact_list or []
    contain_list = contain_list or []
    exclude_list = exclude_list or []

    cols = list(columns)
    lower_map = {c.lower(): c for c in cols}

    for e in exact_list:
        if e.lower() in lower_map:
            return lower_map[e.lower()]

    for c in cols:
        lc = c.lower()
        if all(k in lc for k in contain_list):
            if not any(bad in lc for bad in exclude_list):
                return c

    return None


def detect_xy_columns(df: pd.DataFrame):
    cols = df.columns

    x_col = find_best_column(
        cols,
        exact_list=["x", "coord_x", "patch_x", "x_coord"],
        contain_list=["x"],
        exclude_list=[]
    )
    y_col = find_best_column(
        cols,
        exact_list=["y", "coord_y", "patch_y", "y_coord"],
        contain_list=["y"],
        exclude_list=[]
    )

    if x_col is None or y_col is None:
        raise ValueError(f"鏃犳硶璇嗗埆 x / y 鍧愭爣鍒楋紝璇锋鏌?CSV 鍒楀悕锛歿list(cols)}")

    return x_col, y_col


def detect_score_columns(df: pd.DataFrame):
    cols = df.columns

    clinical_col = (
        find_best_column(cols, exact_list=["clinical_guided_percentile"]) or
        find_best_column(cols, contain_list=["clinical", "guided", "percentile"]) or
        find_best_column(cols, contain_list=["clinical", "guided", "score"]) or
        find_best_column(cols, contain_list=["clinical", "guided"]) or
        find_best_column(cols, contain_list=["clinical"])
    )

    cell_col = (
        find_best_column(cols, exact_list=["cell_guided_percentile"]) or
        find_best_column(cols, contain_list=["cell", "guided", "percentile"]) or
        find_best_column(cols, contain_list=["cell", "guided", "score"]) or
        find_best_column(cols, contain_list=["cell", "guided"]) or
        find_best_column(cols, contain_list=["cell"])
    )

    pathology_self_col = (
        find_best_column(cols, exact_list=["pathology_self_percentile"]) or
        find_best_column(cols, contain_list=["pathology", "self", "percentile"]) or
        find_best_column(cols, contain_list=["pathology", "self", "score"]) or
        find_best_column(cols, contain_list=["pathology", "self"]) or
        find_best_column(cols, contain_list=["self", "percentile"]) or
        find_best_column(cols, contain_list=["self", "score"])
    )

    if clinical_col is None:
        raise ValueError(f"鏃犳硶璇嗗埆 clinical-guided 鍒嗘暟鍒楋紝璇锋鏌?CSV 鍒楀悕锛歿list(cols)}")
    if cell_col is None:
        raise ValueError(f"鏃犳硶璇嗗埆 cell-guided 鍒嗘暟鍒楋紝璇锋鏌?CSV 鍒楀悕锛歿list(cols)}")

    return clinical_col, cell_col, pathology_self_col


def rank_to_percentile(values):
    s = pd.Series(values).rank(method="average", pct=True)
    return s.to_numpy(dtype=float)


def normalize_01(values):
    v = np.asarray(values, dtype=float)
    v = np.nan_to_num(v, nan=np.nanmin(v) if np.any(~np.isnan(v)) else 0.0)

    vmin = np.min(v)
    vmax = np.max(v)
    if vmax <= vmin:
        return np.full_like(v, 0.5, dtype=float)
    return (v - vmin) / (vmax - vmin)


# =========================
# WSI 璇诲彇 / 瑁佸壀
# =========================
def open_slide(slide_path: str):
    ensure_openslide()
    slide = openslide.OpenSlide(slide_path)
    return slide


def build_patch_bbox(df, x_col, y_col, patch_size, slide_w, slide_h, pad_patches=4):
    """
    鏍规嵁 patch 鍧愭爣鑷姩绠椾竴涓鍓
    """
    xs = df[x_col].to_numpy(dtype=float)
    ys = df[y_col].to_numpy(dtype=float)

    x0 = int(np.floor(xs.min()))
    y0 = int(np.floor(ys.min()))
    x1 = int(np.ceil(xs.max() + patch_size))
    y1 = int(np.ceil(ys.max() + patch_size))

    pad = int(pad_patches * patch_size)

    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(slide_w, x1 + pad)
    y1 = min(slide_h, y1 + pad)

    return x0, y0, x1, y1


def read_crop_thumbnail(slide, bbox, max_panel_width=1200, max_panel_height=800):
    """
    鎸?bbox 璇诲彇灞€閮ㄥ尯鍩熺缉鐣ュ浘
    """
    x0, y0, x1, y1 = bbox
    crop_w = x1 - x0
    crop_h = y1 - y0

    ds_x = crop_w / max_panel_width
    ds_y = crop_h / max_panel_height
    target_downsample = max(1.0, ds_x, ds_y)

    level = slide.get_best_level_for_downsample(target_downsample)
    level_downsample = float(slide.level_downsamples[level])

    read_w = max(1, int(math.ceil(crop_w / level_downsample)))
    read_h = max(1, int(math.ceil(crop_h / level_downsample)))

    img = slide.read_region((x0, y0), level, (read_w, read_h)).convert("RGB")

    out_w = max(1, int(round(crop_w / target_downsample)))
    out_h = max(1, int(round(crop_h / target_downsample)))

    if img.size != (out_w, out_h):
        img = img.resize((out_w, out_h), Image.LANCZOS)

    scale_x = img.size[0] / crop_w
    scale_y = img.size[1] / crop_h

    return img, scale_x, scale_y


def make_overlay_image(base_img, df, x_col, y_col, score_col, bbox, patch_size, alpha=0.45, cmap_name="jet"):
    """
    鍦?bbox 瑁佸壀鍥句笂鍙犲姞 patch 绾?attention 鐑浘
    """
    x0, y0, x1, y1 = bbox
    crop_w = x1 - x0
    crop_h = y1 - y0

    base_arr = np.asarray(base_img).astype(np.float32) / 255.0
    h, w = base_arr.shape[:2]

    scale_x = w / crop_w
    scale_y = h / crop_h

    scores = df[score_col].to_numpy(dtype=float)
    if ("percentile" in score_col.lower()) and scores.min() >= 0 and scores.max() <= 1:
        norm_scores = scores
    else:
        norm_scores = normalize_01(scores)

    cmap = cm.get_cmap(cmap_name)

    overlay_rgb = np.zeros_like(base_arr)
    overlay_a = np.zeros((h, w), dtype=np.float32)

    xs = df[x_col].to_numpy(dtype=float)
    ys = df[y_col].to_numpy(dtype=float)

    for x, y, s in zip(xs, ys, norm_scores):
        color = cmap(float(s))[:3]

        tx1 = int(round((x - x0) * scale_x))
        ty1 = int(round((y - y0) * scale_y))
        tx2 = int(round((x + patch_size - x0) * scale_x))
        ty2 = int(round((y + patch_size - y0) * scale_y))

        tx1 = max(0, min(w, tx1))
        ty1 = max(0, min(h, ty1))
        tx2 = max(0, min(w, tx2))
        ty2 = max(0, min(h, ty2))

        if tx2 <= tx1 or ty2 <= ty1:
            continue

        overlay_rgb[ty1:ty2, tx1:tx2, :] = color
        overlay_a[ty1:ty2, tx1:tx2] = np.maximum(overlay_a[ty1:ty2, tx1:tx2], alpha)

    merged = base_arr * (1.0 - overlay_a[..., None]) + overlay_rgb * overlay_a[..., None]
    merged = np.clip(merged * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(merged)


def clamp_xy(x, y, patch_size, slide_w, slide_h):
    x = int(round(x))
    y = int(round(y))
    x = max(0, min(x, max(0, slide_w - patch_size)))
    y = max(0, min(y, max(0, slide_h - patch_size)))
    return x, y


def extract_patch(slide, x, y, patch_size):
    slide_w, slide_h = slide.dimensions
    x, y = clamp_xy(x, y, patch_size, slide_w, slide_h)
    patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
    return patch


# =========================
# Top patch 閫夋嫨
# =========================
def patch_tissue_ratio(patch_img, white_thresh=235):
    """
    Estimate tissue ratio in a cropped patch.
    Pixels brighter than white_thresh are treated as background.
    """
    arr = np.asarray(patch_img.convert("RGB")).astype(np.uint8)
    gray = arr.mean(axis=2)
    tissue_mask = gray < white_thresh
    return float(tissue_mask.mean())


def top_k_rows(
    df,
    x_col,
    y_col,
    score_col,
    k=5,
    slide=None,
    patch_size=256,
    min_tissue_ratio=0.08,
    white_thresh=235,
):
    """
    Select top-k patches by attention score while filtering out nearly blank patches.
    If slide is provided, candidate patches with insufficient tissue are skipped.
    """
    tmp = df.copy()

    if not (("percentile" in score_col.lower()) and (tmp[score_col].min() >= 0) and (tmp[score_col].max() <= 1)):
        tmp["_tmp_rank_pct_"] = rank_to_percentile(tmp[score_col].to_numpy())
        sort_col = "_tmp_rank_pct_"
    else:
        sort_col = score_col

    tmp = tmp.sort_values(sort_col, ascending=False)
    tmp = tmp.drop_duplicates(subset=[x_col, y_col]).reset_index(drop=True)

    if slide is None:
        return tmp.head(k).reset_index(drop=True)

    selected = []
    used_xy = set()

    for _, row in tmp.iterrows():
        x = float(row[x_col])
        y = float(row[y_col])
        xy = (int(round(x)), int(round(y)))
        if xy in used_xy:
            continue

        try:
            patch = extract_patch(slide, x, y, patch_size)
            ratio = patch_tissue_ratio(patch, white_thresh=white_thresh)
        except Exception:
            ratio = 0.0

        if ratio < min_tissue_ratio:
            continue

        selected.append(row)
        used_xy.add(xy)

        if len(selected) >= k:
            break

    # Fallback: if strict tissue filtering yields fewer than k patches,
    # fill remaining slots with the highest-scoring patches.
    if len(selected) < k:
        selected_xy = {
            (int(round(float(r[x_col]))), int(round(float(r[y_col]))))
            for r in selected
        }

        for _, row in tmp.iterrows():
            xy = (int(round(float(row[x_col]))), int(round(float(row[y_col]))))
            if xy in selected_xy:
                continue

            selected.append(row)
            selected_xy.add(xy)

            if len(selected) >= k:
                break

    return pd.DataFrame(selected).reset_index(drop=True)


# =========================
# Panel 缁樺埗
# =========================
def build_panel(
    patient_id,
    wsi_path,
    guided_csv,
    out_path,
    patch_size=256,
    top_k=5
):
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
        pad_patches=4
    )

    wsi_crop, _, _ = read_crop_thumbnail(slide, bbox, max_panel_width=1200, max_panel_height=700)
    clinical_overlay = make_overlay_image(wsi_crop, df, x_col, y_col, clinical_col, bbox, patch_size, alpha=0.45, cmap_name="jet")
    cell_overlay = make_overlay_image(wsi_crop, df, x_col, y_col, cell_col, bbox, patch_size, alpha=0.45, cmap_name="jet")

    clinical_top = top_k_rows(df, x_col, y_col, clinical_col, k=top_k, slide=slide, patch_size=patch_size)
    cell_top = top_k_rows(df, x_col, y_col, cell_col, k=top_k, slide=slide, patch_size=patch_size)

    clinical_patches = []
    for _, row in clinical_top.iterrows():
        p = extract_patch(slide, row[x_col], row[y_col], patch_size)
        clinical_patches.append(p)

    cell_patches = []
    for _, row in cell_top.iterrows():
        p = extract_patch(slide, row[x_col], row[y_col], patch_size)
        cell_patches.append(p)

    fig = plt.figure(figsize=(22, 10))
    gs = fig.add_gridspec(nrows=2, ncols=15, height_ratios=[4.4, 1.5], hspace=0.15, wspace=0.05)

    ax_wsi = fig.add_subplot(gs[0, 0:5])
    ax_cln = fig.add_subplot(gs[0, 5:10])
    ax_cell = fig.add_subplot(gs[0, 10:15])

    for ax, img, title in [
        (ax_wsi, wsi_crop, f"{patient_id} | Whole-slide image"),
        (ax_cln, clinical_overlay, f"{patient_id} | Clinical-guided pathology attention"),
        (ax_cell, cell_overlay, f"{patient_id} | Morphology-guided pathology attention"),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=16)
        ax.axis("off")

    ax_info = fig.add_subplot(gs[1, 0:5])
    ax_info.axis("off")
    info_text = (
        f"Patient ID: {patient_id}\n"
        f"Patch size: {patch_size} 脳 {patch_size}\n"
        f"Top patches: {top_k}"
    )
    ax_info.text(0.02, 0.95, info_text, va="top", ha="left", fontsize=15)

    gs_cln = gs[1, 5:10].subgridspec(2, top_k, height_ratios=[0.25, 1.0], hspace=0.05, wspace=0.15)
    ax_cln_title = fig.add_subplot(gs_cln[0, :])
    ax_cln_title.axis("off")
    ax_cln_title.text(0.5, 0.4, f"Top {top_k} clinical-guided patches", ha="center", va="center", fontsize=15)

    for i in range(top_k):
        ax = fig.add_subplot(gs_cln[1, i])
        if i < len(clinical_patches):
            ax.imshow(clinical_patches[i])
        ax.set_title(f"Top {i+1}", fontsize=12)
        ax.axis("off")

    gs_cell = gs[1, 10:15].subgridspec(2, top_k, height_ratios=[0.25, 1.0], hspace=0.05, wspace=0.15)
    ax_cell_title = fig.add_subplot(gs_cell[0, :])
    ax_cell_title.axis("off")
    ax_cell_title.text(0.5, 0.4, f"Top {top_k} morphology-guided patches", ha="center", va="center", fontsize=15)

    for i in range(top_k):
        ax = fig.add_subplot(gs_cell[1, i])
        if i < len(cell_patches):
            ax.imshow(cell_patches[i])
        ax.set_title(f"Top {i+1}", fontsize=12)
        ax.axis("off")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    slide.close()

    print("=" * 80)
    print(f"Patient ID  : {patient_id}")
    print(f"WSI file    : {wsi_path}")
    print(f"Guided CSV  : {guided_csv}")
    print(f"Output path : {out_path}")
    print("=" * 80)
    print("Done.")


# =========================
# main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_id", type=str, required=True, help="鎮ｈ€?ID锛屼緥濡?P001")
    parser.add_argument("--tiff_root", type=str, required=True, help="WSI 鏍圭洰褰曪紝渚嬪 /path/to/wsi_tiles")
    parser.add_argument("--guided_csv", type=str, required=True, help="guided attention CSV 鏂囦欢璺緞")
    parser.add_argument("--out_path", type=str, required=True, help="杈撳嚭 panel png 璺緞")
    parser.add_argument("--patch_size", type=int, default=256, help="patch size锛岄粯璁?256")
    parser.add_argument("--top_k", type=int, default=5, help="灞曠ず top-k patch锛岄粯璁?5")
    args = parser.parse_args()

    case_dir = Path(args.tiff_root) / args.patient_id
    if not case_dir.exists():
        raise FileNotFoundError(f"鎮ｈ€呯洰褰曚笉瀛樺湪: {case_dir}")

    wsi_path = choose_wsi_file(case_dir)

    build_panel(
        patient_id=args.patient_id,
        wsi_path=wsi_path,
        guided_csv=args.guided_csv,
        out_path=args.out_path,
        patch_size=args.patch_size,
        top_k=args.top_k
    )


if __name__ == "__main__":
    main()
