# -*- coding: utf-8 -*-
"""
Generate clear professor-review boards for BiCrossSurv attention visualization.

Folder structure required:

attention_review/low_case/
  wsi.png
  clinical_attention.png
  cell_attention.png
  clinical_top1.png ... clinical_top10.png
  cell_top1.png ... cell_top10.png

attention_review/high_case/
  wsi.png
  clinical_attention.png
  cell_attention.png
  clinical_top1.png ... clinical_top10.png
  cell_top1.png ... cell_top10.png

Run:
python make_attention_top10_boards.py \
  --low_dir attention_review/low_case \
  --low_id P001 \
  --high_dir attention_review/high_case \
  --high_id P003 \
  --out_dir attention_review/output_top10
"""

import argparse
from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_img(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing image: {path}")
    return Image.open(path).convert("RGB")


def crop_white_margin(img, bg=(255, 255, 255), tolerance=12, pad=20):
    """
    Crop large white margins automatically.
    """
    img = img.convert("RGB")
    bg_img = Image.new("RGB", img.size, bg)
    diff = ImageOps.invert(ImageOps.grayscale(Image.eval(ImageOps.difference(img, bg_img), lambda p: 255 if p > tolerance else 0)))
    bbox = ImageOps.invert(diff).getbbox()

    if bbox is None:
        return img

    left, upper, right, lower = bbox
    left = max(left - pad, 0)
    upper = max(upper - pad, 0)
    right = min(right + pad, img.size[0])
    lower = min(lower + pad, img.size[1])
    return img.crop((left, upper, right, lower))


def show_image(ax, img_path, title=None, fontsize=12):
    img = load_img(img_path)
    ax.imshow(img)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=fontsize, fontweight="bold", pad=6)


def draw_top10_patch_block(fig, gs_slot, case_dir, prefix, title):
    """
    Draw top 10 patches as 2 rows 脳 5 columns.
    prefix: clinical or cell
    """
    sub = gs_slot.subgridspec(
        3, 5,
        height_ratios=[0.18, 1.0, 1.0],
        hspace=0.18,
        wspace=0.08
    )

    ax_title = fig.add_subplot(sub[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        title,
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    for i in range(10):
        row = 1 + i // 5
        col = i % 5
        ax = fig.add_subplot(sub[row, col])
        patch_path = Path(case_dir) / f"{prefix}_top{i + 1}.png"
        show_image(ax, patch_path, f"Top {i + 1}", fontsize=9)


def make_case_board(case_dir, case_id, risk_label, out_base):
    case_dir = Path(case_dir)

    required = [
        "wsi.png",
        "clinical_attention.png",
        "cell_attention.png",
    ]
    for name in required:
        if not (case_dir / name).exists():
            raise FileNotFoundError(f"Missing required file: {case_dir / name}")

    for prefix in ["clinical", "cell"]:
        for i in range(1, 11):
            p = case_dir / f"{prefix}_top{i}.png"
            if not p.exists():
                raise FileNotFoundError(f"Missing top patch: {p}")

    fig = plt.figure(figsize=(24, 15), dpi=200)
    gs = fig.add_gridspec(
        4, 6,
        height_ratios=[0.28, 2.6, 2.4, 0.25],
        hspace=0.32,
        wspace=0.18
    )

    title_color = "#1f4e79" if "Low" in risk_label else "#8b1a1a"

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        f"{risk_label}: BiCrossSurv attention map | Patient ID: {case_id}",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold",
        color=title_color
    )

    # Top row: WSI + attention maps
    ax_wsi = fig.add_subplot(gs[1, 0:2])
    ax_clin = fig.add_subplot(gs[1, 2:4])
    ax_cell = fig.add_subplot(gs[1, 4:6])

    show_image(ax_wsi, case_dir / "wsi.png", "Whole-slide image", fontsize=14)
    show_image(ax_clin, case_dir / "clinical_attention.png", "Clinical-guided pathology attention", fontsize=14)
    show_image(ax_cell, case_dir / "cell_attention.png", "Cell-guided pathology attention", fontsize=14)

    # Bottom: top 10 patches
    draw_top10_patch_block(
        fig,
        gs[2, 0:3],
        case_dir,
        "clinical",
        "Top 10 clinical-guided patches"
    )

    draw_top10_patch_block(
        fig,
        gs[2, 3:6],
        case_dir,
        "cell",
        "Top 10 cell-guided patches"
    )

    ax_footer = fig.add_subplot(gs[3, :])
    ax_footer.axis("off")
    ax_footer.text(
        0.02, 0.5,
        f"Patient ID: {case_id}    Patch size: 256 脳 256 pixels    Top patches: 10",
        ha="left",
        va="center",
        fontsize=12
    )
    ax_footer.text(
        0.98, 0.5,
        "Warmer colors indicate higher attention weights.",
        ha="right",
        va="center",
        fontsize=12
    )

    fig.savefig(str(out_base) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(out_base) + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", str(out_base) + ".png")
    print("Saved:", str(out_base) + ".pdf")


def make_comparison_board(low_dir, low_id, high_dir, high_id, out_base):
    low_dir = Path(low_dir)
    high_dir = Path(high_dir)

    fig = plt.figure(figsize=(24, 14), dpi=200)
    gs = fig.add_gridspec(
        4, 6,
        height_ratios=[0.25, 2.4, 2.2, 0.6],
        hspace=0.32,
        wspace=0.18
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "Low-risk versus high-risk BiCrossSurv attention patterns",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold"
    )

    # Low risk top row
    show_image(fig.add_subplot(gs[1, 0]), low_dir / "wsi.png", f"Low-risk\n{low_id}\nWSI", fontsize=11)
    show_image(fig.add_subplot(gs[1, 1]), low_dir / "clinical_attention.png", "Clinical-guided", fontsize=11)
    show_image(fig.add_subplot(gs[1, 2]), low_dir / "cell_attention.png", "Cell-guided", fontsize=11)

    # High risk top row
    show_image(fig.add_subplot(gs[1, 3]), high_dir / "wsi.png", f"High-risk\n{high_id}\nWSI", fontsize=11)
    show_image(fig.add_subplot(gs[1, 4]), high_dir / "clinical_attention.png", "Clinical-guided", fontsize=11)
    show_image(fig.add_subplot(gs[1, 5]), high_dir / "cell_attention.png", "Cell-guided", fontsize=11)

    # Top 10 cell-guided patches for quick comparison
    draw_top10_patch_block(
        fig,
        gs[2, 0:3],
        low_dir,
        "cell",
        "Low-risk: Top 10 cell-guided patches"
    )

    draw_top10_patch_block(
        fig,
        gs[2, 3:6],
        high_dir,
        "cell",
        "High-risk: Top 10 cell-guided patches"
    )

    ax_q = fig.add_subplot(gs[3, :])
    ax_q.axis("off")
    text = (
        "Questions for pathologist review: "
        "1) Are high-attention regions diagnostically meaningful?  "
        "2) Do high-risk regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?  "
        "3) Do low-risk regions correspond to preserved glandular architecture or orderly cellular arrangement?  "
        "4) Are there artifacts, tissue edges or non-informative regions receiving high attention?"
    )
    ax_q.text(
        0.02, 0.7,
        text,
        ha="left",
        va="center",
        fontsize=12,
        wrap=True
    )

    fig.savefig(str(out_base) + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(out_base) + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", str(out_base) + ".png")
    print("Saved:", str(out_base) + ".pdf")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--low_dir", required=True, help="Folder of low-risk case images")
    parser.add_argument("--low_id", required=True)

    parser.add_argument("--high_dir", required=True, help="Folder of high-risk case images")
    parser.add_argument("--high_id", required=True)

    parser.add_argument("--out_dir", required=True)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    make_case_board(
        case_dir=args.low_dir,
        case_id=args.low_id,
        risk_label="Low-risk representative case",
        out_base=out_dir / "low_risk_top10_board"
    )

    make_case_board(
        case_dir=args.high_dir,
        case_id=args.high_id,
        risk_label="High-risk representative case",
        out_base=out_dir / "high_risk_top10_board"
    )

    make_comparison_board(
        low_dir=args.low_dir,
        low_id=args.low_id,
        high_dir=args.high_dir,
        high_id=args.high_id,
        out_base=out_dir / "comparison_top10_board"
    )


if __name__ == "__main__":
    main()

