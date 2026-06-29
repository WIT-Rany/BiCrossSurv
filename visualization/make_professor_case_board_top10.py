# -*- coding: utf-8 -*-
"""
Generate a high-resolution professor-review board for one BiCrossSurv case.

Input:
1) one WSI image
2) one clinical-guided pathology attention image
3) one cell-guided pathology attention image
4) one folder containing top-10 clinical-guided patch images
5) one folder containing top-10 cell-guided patch images

Output:
- one high-resolution PNG
- one PDF

Example:
python make_professor_case_board_top10.py \
    --case_id P001 \
    --risk_label "Low-risk representative case" \
    --wsi outcome/review_assets/P001/wsi.png \
    --clinical_attn outcome/review_assets/P001/clinical_attention.png \
    --cell_attn outcome/review_assets/P001/cell_attention.png \
    --clinical_patch_dir outcome/review_assets/P001/top10_clinical \
    --cell_patch_dir outcome/review_assets/P001/top10_cell \
    --out_dir attention_review/final_boards \
    --dpi 600

Author note:
- This script assumes each patch folder contains at least 10 images.
- Images are sorted naturally by filename.
- Recommended patch names:
  top1.png, top2.png, ..., top10.png
"""

import os
import re
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
import matplotlib.pyplot as plt


# ----------------------------
# Utilities
# ----------------------------
def natural_key(s):
    """Natural sort key."""
    s = str(s)
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]


def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find image: {path}")
    return Image.open(path).convert("RGB")


def trim_white_margin(pil_img, tolerance=250):
    """
    Remove large white margins around an image.
    White background threshold controlled by tolerance.
    """
    arr = np.array(pil_img)
    if arr.ndim == 3:
        mask = np.any(arr < tolerance, axis=2)
    else:
        mask = arr < tolerance

    coords = np.argwhere(mask)
    if coords.size == 0:
        return pil_img

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return pil_img.crop((x0, y0, x1, y1))


def list_image_files(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Cannot find folder: {folder}")

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    files = [p for p in folder.iterdir() if p.suffix.lower() in exts]
    files = sorted(files, key=natural_key)
    return files


def get_top_k_images(folder, top_k=10):
    files = list_image_files(folder)
    if len(files) < top_k:
        raise ValueError(
            f"Folder {folder} contains only {len(files)} images, but top_k={top_k} is required."
        )
    return files[:top_k]


def show_pil(ax, pil_img, title=None, title_size=13):
    ax.imshow(pil_img)
    ax.axis("off")
    if title is not None:
        ax.set_title(title, fontsize=title_size, pad=10)


def add_patch_grid(fig, patch_paths, left, bottom, width, height,
                   title, top_k=10, ncols=5,
                   title_fontsize=16, patch_label_size=10):
    """
    Draw a grid of top patches.
    Layout default: 2 rows x 5 columns for top 10.
    """
    nrows = int(np.ceil(top_k / ncols))

    # title area
    title_ax = fig.add_axes([left, bottom + height + 0.012, width, 0.03])
    title_ax.axis("off")
    title_ax.text(
        0.5, 0.5, title,
        ha="center", va="center",
        fontsize=title_fontsize
    )

    pad_x = 0.008
    pad_y = 0.018

    cell_w = (width - pad_x * (ncols - 1)) / ncols
    cell_h = (height - pad_y * (nrows - 1)) / nrows

    for i in range(top_k):
        r = i // ncols
        c = i % ncols

        x = left + c * (cell_w + pad_x)
        y = bottom + (nrows - 1 - r) * (cell_h + pad_y)

        ax = fig.add_axes([x, y, cell_w, cell_h])
        img = trim_white_margin(load_image(patch_paths[i]))
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(f"Top {i+1}", fontsize=patch_label_size, pad=4)


# ----------------------------
# Main figure generator
# ----------------------------
def make_case_board(
    case_id,
    risk_label,
    wsi_path,
    clinical_attn_path,
    cell_attn_path,
    clinical_patch_dir,
    cell_patch_dir,
    out_dir,
    top_k=10,
    dpi=600,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load main images
    wsi_img = trim_white_margin(load_image(wsi_path))
    clinical_attn_img = trim_white_margin(load_image(clinical_attn_path))
    cell_attn_img = trim_white_margin(load_image(cell_attn_path))

    # load top patch images
    clinical_patch_paths = get_top_k_images(clinical_patch_dir, top_k=top_k)
    cell_patch_paths = get_top_k_images(cell_patch_dir, top_k=top_k)

    # figure canvas
    fig = plt.figure(figsize=(24, 14), dpi=dpi)
    fig.patch.set_facecolor("white")

    # overall title
    fig.text(
        0.5, 0.965,
        f"{case_id} | {risk_label}",
        ha="center", va="top",
        fontsize=24, fontweight="bold"
    )

    # ----------------------------
    # Top row: WSI + 2 attention maps
    # ----------------------------
    top_y = 0.68
    main_h = 0.23
    main_w = 0.27
    gap = 0.035

    x1 = 0.05
    x2 = x1 + main_w + gap
    x3 = x2 + main_w + gap

    ax1 = fig.add_axes([x1, top_y, main_w, main_h])
    show_pil(ax1, wsi_img, f"{case_id} | Whole-slide image", title_size=18)

    ax2 = fig.add_axes([x2, top_y, main_w, main_h])
    show_pil(ax2, clinical_attn_img, f"{case_id} | Clinical-guided pathology attention", title_size=18)

    ax3 = fig.add_axes([x3, top_y, main_w, main_h])
    show_pil(ax3, cell_attn_img, f"{case_id} | Cell-guided pathology attention", title_size=18)

    # patient info
    fig.text(
        0.055, 0.565,
        f"Patient ID: {case_id}\n"
        f"Patch size: 256 脳 256\n"
        f"Top patches: {top_k}",
        fontsize=18, ha="left", va="top"
    )

    # ----------------------------
    # Bottom patch grids
    # ----------------------------
    add_patch_grid(
        fig,
        clinical_patch_paths,
        left=0.36,
        bottom=0.29,
        width=0.58,
        height=0.18,
        title=f"Top {top_k} clinical-guided patches",
        top_k=top_k,
        ncols=5,
        title_fontsize=18,
        patch_label_size=11
    )

    add_patch_grid(
        fig,
        cell_patch_paths,
        left=0.36,
        bottom=0.06,
        width=0.58,
        height=0.18,
        title=f"Top {top_k} cell-guided patches",
        top_k=top_k,
        ncols=5,
        title_fontsize=18,
        patch_label_size=11
    )

    # footer legend
    fig.text(
        0.5, 0.015,
        "Attention maps indicate regions attended by BiCrossSurv (warmer color indicates higher attention).",
        ha="center", va="bottom", fontsize=16
    )

    # save
    safe_case = str(case_id).replace("/", "_").replace(" ", "_")
    png_path = out_dir / f"{safe_case}_professor_board_top{top_k}.png"
    pdf_path = out_dir / f"{safe_case}_professor_board_top{top_k}.pdf"

    plt.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Make a high-resolution BiCrossSurv professor board (Top 10 patches).")
    parser.add_argument("--case_id", type=str, required=True, help="Patient ID, e.g. P001")
    parser.add_argument("--risk_label", type=str, required=True, help='e.g. "Low-risk representative case"')
    parser.add_argument("--wsi", type=str, required=True, help="Path to WSI image")
    parser.add_argument("--clinical_attn", type=str, required=True, help="Path to clinical-guided attention image")
    parser.add_argument("--cell_attn", type=str, required=True, help="Path to cell-guided attention image")
    parser.add_argument("--clinical_patch_dir", type=str, required=True, help="Folder containing top-10 clinical-guided patches")
    parser.add_argument("--cell_patch_dir", type=str, required=True, help="Folder containing top-10 cell-guided patches")
    parser.add_argument("--out_dir", type=str, required=True, help="Output folder")
    parser.add_argument("--top_k", type=int, default=10, help="Number of top patches, default=10")
    parser.add_argument("--dpi", type=int, default=600, help="Output dpi, default=600")

    args = parser.parse_args()

    make_case_board(
        case_id=args.case_id,
        risk_label=args.risk_label,
        wsi_path=args.wsi,
        clinical_attn_path=args.clinical_attn,
        cell_attn_path=args.cell_attn,
        clinical_patch_dir=args.clinical_patch_dir,
        cell_patch_dir=args.cell_patch_dir,
        out_dir=args.out_dir,
        top_k=args.top_k,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
