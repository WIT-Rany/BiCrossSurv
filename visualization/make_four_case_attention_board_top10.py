# -*- coding: utf-8 -*-
"""
Generate professor-friendly BiCrossSurv attention boards:
- 2 low-risk cases
- 2 high-risk cases
- Top 10 clinical-guided patches
- Top 10 cell-guided patches
- High-resolution outputs

Prerequisite:
1) First run visualize_bicrosssurv_guided_attention.py for each case,
   so that each case has a CSV named:
   {patient_id}_guided_patch_attention_scores.csv
2) Original WSI files are available under --wsi_root.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Rectangle
from PIL import Image

try:
    import openslide
except Exception:
    openslide = None

PATCH_SIZE = 256
BG = "white"


def find_first_existing(paths):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    return None


def find_attention_csv(attn_root: Path, pid: str) -> Path:
    candidates = [
        attn_root / pid / f"{pid}_guided_patch_attention_scores.csv",
        attn_root / f"{pid}_guided_patch_attention_scores.csv",
    ]
    fp = find_first_existing(candidates)
    if fp is None:
        raise FileNotFoundError(f"Cannot find attention CSV for {pid} under {attn_root}")
    return fp


def find_wsi_path(wsi_root: Path, pid: str) -> Path:
    patterns = [
        f"{pid}*.tif",
        f"{pid}*.tiff",
        f"{pid}*.svs",
        f"{pid}*.ndpi",
        f"{pid}*.mrxs",
    ]
    for pat in patterns:
        hits = sorted(wsi_root.rglob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Cannot find WSI for {pid} under {wsi_root}")


def open_slide(slide_path: Path):
    if openslide is None:
        raise ImportError("openslide-python is not available. Please install it first.")
    return openslide.OpenSlide(str(slide_path))


def get_thumbnail_and_scale(slide, max_dim=1800):
    w, h = slide.dimensions
    scale = max(w, h) / float(max_dim)
    thumb_w = max(1, int(round(w / scale)))
    thumb_h = max(1, int(round(h / scale)))
    thumb = slide.get_thumbnail((thumb_w, thumb_h)).convert("RGB")
    return thumb, (thumb_w / w), (thumb_h / h)


def make_overlay_image(slide, df, score_col, max_dim=1800, alpha=0.58, cmap_name="turbo"):
    thumb, sx, sy = get_thumbnail_and_scale(slide, max_dim=max_dim)
    arr = np.asarray(thumb).copy()

    fig_w = arr.shape[1] / 100.0
    fig_h = arr.shape[0] / 100.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    ax.imshow(arr)
    ax.axis("off")
    cmap = cm.get_cmap(cmap_name)

    vals = df[score_col].values.astype(float)
    vmin = np.nanmin(vals)
    vmax = np.nanmax(vals)
    denom = vmax - vmin if vmax > vmin else 1.0

    for _, r in df.iterrows():
        x = float(r["x"])
        y = float(r["y"])
        s = float(r[score_col])
        sn = (s - vmin) / denom
        color = cmap(sn)
        ax.add_patch(Rectangle(
            (x * sx, y * sy),
            PATCH_SIZE * sx,
            PATCH_SIZE * sy,
            facecolor=color,
            edgecolor='none',
            alpha=alpha
        ))

    fig.canvas.draw()
    out = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    out = out.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return Image.fromarray(out)


def crop_patch(slide, x, y, patch_size=PATCH_SIZE):
    patch = slide.read_region((int(x), int(y)), 0, (patch_size, patch_size)).convert("RGB")
    return patch


def get_topk_patches(slide, df, score_col, topk=10):
    top_df = df.sort_values(score_col, ascending=False).head(topk).reset_index(drop=True)
    patches = []
    for i, r in top_df.iterrows():
        patch = crop_patch(slide, r["x"], r["y"])
        patches.append((i + 1, patch, r[score_col]))
    return patches


def add_pil_to_axis(ax, img, title=None):
    ax.imshow(np.asarray(img))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, pad=6)


def render_case_board(pid, risk_label, slide_path, csv_path, out_png, out_pdf=None,
                      topk=10, max_dim=1800, dpi=420):
    slide = open_slide(slide_path)
    df = pd.read_csv(csv_path)

    thumb, _, _ = get_thumbnail_and_scale(slide, max_dim=max_dim)
    clinical_overlay = make_overlay_image(slide, df, "clinical_guided_percentile", max_dim=max_dim)
    cell_overlay = make_overlay_image(slide, df, "cell_guided_percentile", max_dim=max_dim)

    top_clin = get_topk_patches(slide, df, "clinical_guided_percentile", topk=topk)
    top_cell = get_topk_patches(slide, df, "cell_guided_percentile", topk=topk)

    fig = plt.figure(figsize=(22, 14), facecolor=BG)
    outer = fig.add_gridspec(3, 1, height_ratios=[2.9, 1.6, 1.6], hspace=0.28)

    top = outer[0].subgridspec(1, 3, wspace=0.10)
    ax1 = fig.add_subplot(top[0, 0])
    ax2 = fig.add_subplot(top[0, 1])
    ax3 = fig.add_subplot(top[0, 2])

    add_pil_to_axis(ax1, thumb, f"{pid} | Whole-slide image")
    add_pil_to_axis(ax2, clinical_overlay, f"{pid} | Clinical-guided pathology attention")
    add_pil_to_axis(ax3, cell_overlay, f"{pid} | Cell-guided pathology attention")

    row2 = outer[1].subgridspec(1, topk, wspace=0.06)
    for i, (rank, patch, score) in enumerate(top_clin):
        ax = fig.add_subplot(row2[0, i])
        add_pil_to_axis(ax, patch, f"Top {rank}")
    fig.text(0.5, 0.42, f"Top {topk} clinical-guided patches",
             ha="center", va="bottom", fontsize=14, fontweight="bold")

    row3 = outer[2].subgridspec(1, topk, wspace=0.06)
    for i, (rank, patch, score) in enumerate(top_cell):
        ax = fig.add_subplot(row3[0, i])
        add_pil_to_axis(ax, patch, f"Top {rank}")
    fig.text(0.5, 0.115, f"Top {topk} cell-guided patches",
             ha="center", va="bottom", fontsize=14, fontweight="bold")

    title = f"{risk_label} representative case: BiCrossSurv attention map"
    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)

    note = (
        f"Patient ID: {pid}\n"
        f"Patch size: {PATCH_SIZE} × {PATCH_SIZE}\n"
        f"Top patches per attention map: {topk}\n"
        f"Warmer colors indicate higher attention weights."
    )
    fig.text(0.015, 0.50, note, fontsize=12, va="top")

    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.04)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor=BG)
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    slide.close()


def stitch_four_boards(image_paths, out_png, out_pdf=None, dpi=320,
                       title="BiCrossSurv attention review board (2 low-risk + 2 high-risk cases)"):
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    widths = [im.width for im in imgs]
    heights = [im.height for im in imgs]

    cell_w = max(widths)
    cell_h = max(heights)
    margin = 40
    header = 140

    canvas_w = cell_w * 2 + margin * 3
    canvas_h = cell_h * 2 + margin * 3 + header

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")

    positions = [
        (margin, header + margin),
        (cell_w + margin * 2, header + margin),
        (margin, header + cell_h + margin * 2),
        (cell_w + margin * 2, header + cell_h + margin * 2),
    ]
    for im, (x, y) in zip(imgs, positions):
        canvas.paste(im, (x, y))

    fig_w = canvas_w / 160
    fig_h = canvas_h / 160
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.imshow(canvas)
    ax.axis("off")
    fig.suptitle(title, fontsize=22, fontweight="bold", y=0.995)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsi_root", required=True, help="Folder containing original WSI files")
    parser.add_argument("--attn_root", required=True, help="Folder containing attention CSV outputs")
    parser.add_argument("--low_ids", nargs=2, required=True, help="Two low-risk patient IDs")
    parser.add_argument("--high_ids", nargs=2, required=True, help="Two high-risk patient IDs")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=420)
    parser.add_argument("--max_dim", type=int, default=1800)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wsi_root = Path(args.wsi_root)
    attn_root = Path(args.attn_root)

    order = [
        (args.low_ids[0], "Low-risk"),
        (args.low_ids[1], "Low-risk"),
        (args.high_ids[0], "High-risk"),
        (args.high_ids[1], "High-risk"),
    ]

    board_paths = []
    for pid, risk in order:
        slide_path = find_wsi_path(wsi_root, pid)
        csv_path = find_attention_csv(attn_root, pid)
        out_png = out_dir / f"{pid}_{risk.lower().replace('-', '_')}_top{args.topk}_board.png"
        out_pdf = out_dir / f"{pid}_{risk.lower().replace('-', '_')}_top{args.topk}_board.pdf"

        print(f"[INFO] Rendering case board for {pid}")
        print(f"       WSI : {slide_path}")
        print(f"       CSV : {csv_path}")

        render_case_board(
            pid=pid,
            risk_label=risk,
            slide_path=slide_path,
            csv_path=csv_path,
            out_png=out_png,
            out_pdf=out_pdf,
            topk=args.topk,
            max_dim=args.max_dim,
            dpi=args.dpi,
        )
        board_paths.append(out_png)

    comp_png = out_dir / f"four_case_attention_review_top{args.topk}.png"
    comp_pdf = out_dir / f"four_case_attention_review_top{args.topk}.pdf"
    stitch_four_boards(board_paths, comp_png, comp_pdf)

    print("\nDone.")
    print("Saved per-case boards:")
    for p in board_paths:
        print(f"  {p}")
    print(f"Saved 4-case board: {comp_png}")
    print(f"Saved 4-case board: {comp_pdf}")


if __name__ == "__main__":
    main()