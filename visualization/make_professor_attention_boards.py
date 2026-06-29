# -*- coding: utf-8 -*-
"""
Generate attention review boards for pathologist/professor review.

Outputs:
1) low_risk_review_board.png/pdf
2) high_risk_review_board.png/pdf
3) comparison_board.png/pdf
4) pathologist_review_form.csv

Example:
python make_professor_attention_boards.py \
  --low_dir ./attention_review/low_case \
  --low_id P001 \
  --high_dir ./attention_review/high_case \
  --high_id P005 \
  --out_dir ./attention_review/output
"""

import os
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageOps


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_img(path, fallback_text=None):
    """
    Load image. If missing, return a blank placeholder.
    """
    path = Path(path)
    if path.exists():
        return Image.open(path).convert("RGB")

    img = Image.new("RGB", (600, 400), "white")
    return img


def add_img(ax, img_path, title=None, border=True):
    img = load_img(img_path)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    if border:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_edgecolor("#999999")


def add_text_box(ax, title, lines):
    ax.axis("off")
    ax.text(
        0.02, 0.95,
        title,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold"
    )
    y = 0.78
    for line in lines:
        ax.text(
            0.02, y,
            f"鈥?{line}",
            ha="left",
            va="top",
            fontsize=10,
            wrap=True
        )
        y -= 0.18


def get_patch_paths(case_dir, prefix):
    return [Path(case_dir) / f"{prefix}_top{i}.png" for i in range(1, 6)]


def get_zoom_paths(case_dir):
    paths = []
    for i in range(1, 4):
        p = Path(case_dir) / f"zoom{i}.png"
        if p.exists():
            paths.append(p)
    return paths


def make_case_board(case_dir, case_id, risk_label, out_prefix):
    """
    One board for one case:
    Top: WSI + two attention maps
    Middle: Top 5 clinical-guided + Top 5 cell-guided patches
    Bottom: QuPath zooms + review questions
    """
    case_dir = Path(case_dir)
    out_prefix = Path(out_prefix)
    ensure_dir(out_prefix.parent)

    wsi = case_dir / "wsi.png"
    clinical_attn = case_dir / "clinical_attention.png"
    cell_attn = case_dir / "cell_attention.png"

    clinical_patches = get_patch_paths(case_dir, "clinical")
    cell_patches = get_patch_paths(case_dir, "cell")
    zoom_paths = get_zoom_paths(case_dir)

    fig = plt.figure(figsize=(18, 12), dpi=300)
    gs = GridSpec(
        6, 15,
        figure=fig,
        height_ratios=[0.35, 3.1, 0.35, 1.25, 1.25, 0.35],
        hspace=0.55,
        wspace=0.35
    )

    # Title
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    color = "#1f4e79" if "Low" in risk_label else "#8b1a1a"
    ax_title.text(
        0.5, 0.5,
        f"{risk_label} | Patient ID: {case_id}",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=color
    )

    # Top row
    ax1 = fig.add_subplot(gs[1, 0:5])
    ax2 = fig.add_subplot(gs[1, 5:10])
    ax3 = fig.add_subplot(gs[1, 10:15])

    add_img(ax1, wsi, "Original WSI")
    add_img(ax2, clinical_attn, "Clinical-guided pathology attention")
    add_img(ax3, cell_attn, "Cell-guided pathology attention")

    # Patch titles
    ax_patch_title1 = fig.add_subplot(gs[2, 0:7])
    ax_patch_title1.axis("off")
    ax_patch_title1.text(
        0.5, 0.5,
        "Top 5 clinical-guided patches",
        ha="center", va="center",
        fontsize=12, fontweight="bold"
    )

    ax_patch_title2 = fig.add_subplot(gs[2, 8:15])
    ax_patch_title2.axis("off")
    ax_patch_title2.text(
        0.5, 0.5,
        "Top 5 cell-guided patches",
        ha="center", va="center",
        fontsize=12, fontweight="bold"
    )

    # Clinical top patches
    for i, p in enumerate(clinical_patches):
        ax = fig.add_subplot(gs[3, i])
        add_img(ax, p, f"Top {i + 1}", border=True)

    # Cell top patches
    for i, p in enumerate(cell_patches):
        ax = fig.add_subplot(gs[3, 8 + i])
        add_img(ax, p, f"Top {i + 1}", border=True)

    # QuPath zooms
    zoom_title = fig.add_subplot(gs[4, 0:3])
    zoom_title.axis("off")
    zoom_title.text(
        0.02, 0.85,
        "QuPath zoom-in views",
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold"
    )
    zoom_title.text(
        0.02, 0.55,
        "Use these views for\npathologist review.",
        ha="left",
        va="top",
        fontsize=10
    )

    for i in range(3):
        ax = fig.add_subplot(gs[4, 3 + i * 2:5 + i * 2])
        if i < len(zoom_paths):
            add_img(ax, zoom_paths[i], f"Zoom {i + 1}", border=True)
        else:
            ax.axis("off")
            ax.text(
                0.5, 0.5,
                f"Zoom {i + 1}\nnot provided",
                ha="center",
                va="center",
                fontsize=10,
                color="gray"
            )

    # Review questions
    if "Low" in risk_label:
        questions = [
            "Are high-attention regions diagnostically meaningful?",
            "Do they correspond to preserved glandular architecture or orderly cell arrangement?",
            "Are there any artifacts, tissue edges or non-informative regions?",
        ]
    else:
        questions = [
            "Are high-attention regions tumor-rich?",
            "Do they show nuclear hyperchromasia, dense cellularity or architectural disorder?",
            "Are these regions consistent with aggressive histological patterns?",
        ]

    ax_q = fig.add_subplot(gs[4, 10:15])
    add_text_box(ax_q, "Questions for pathologist review", questions)

    # Footer
    ax_footer = fig.add_subplot(gs[5, :])
    ax_footer.axis("off")
    ax_footer.text(
        0.5, 0.5,
        "Warmer colors indicate higher attention weights. Patch size: 256 脳 256 pixels.",
        ha="center",
        va="center",
        fontsize=10
    )

    fig.savefig(str(out_prefix) + ".png", bbox_inches="tight")
    fig.savefig(str(out_prefix) + ".pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_prefix}.png")
    print(f"Saved: {out_prefix}.pdf")


def make_comparison_board(low_dir, low_id, high_dir, high_id, out_prefix):
    """
    One comparison board: low-risk vs high-risk.
    This is useful as the final summary slide.
    """
    low_dir = Path(low_dir)
    high_dir = Path(high_dir)
    out_prefix = Path(out_prefix)
    ensure_dir(out_prefix.parent)

    fig = plt.figure(figsize=(18, 10), dpi=300)
    gs = GridSpec(
        5, 12,
        figure=fig,
        height_ratios=[0.35, 2.8, 1.2, 1.2, 0.4],
        hspace=0.55,
        wspace=0.35
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "Low-risk versus high-risk attention patterns",
        ha="center", va="center",
        fontsize=18, fontweight="bold"
    )

    # Low-risk row
    add_img(fig.add_subplot(gs[1, 0:2]), low_dir / "wsi.png", f"Low-risk\n{low_id}\nWSI")
    add_img(fig.add_subplot(gs[1, 2:4]), low_dir / "clinical_attention.png", "Clinical-guided")
    add_img(fig.add_subplot(gs[1, 4:6]), low_dir / "cell_attention.png", "Cell-guided")

    # High-risk row
    add_img(fig.add_subplot(gs[1, 6:8]), high_dir / "wsi.png", f"High-risk\n{high_id}\nWSI")
    add_img(fig.add_subplot(gs[1, 8:10]), high_dir / "clinical_attention.png", "Clinical-guided")
    add_img(fig.add_subplot(gs[1, 10:12]), high_dir / "cell_attention.png", "Cell-guided")

    # Representative patches
    for i, p in enumerate(get_patch_paths(low_dir, "cell")[:5]):
        ax = fig.add_subplot(gs[2, i])
        add_img(ax, p, f"Low Top {i + 1}", border=True)

    for i, p in enumerate(get_patch_paths(high_dir, "cell")[:5]):
        ax = fig.add_subplot(gs[2, 7 + i])
        add_img(ax, p, f"High Top {i + 1}", border=True)

    # Summary table-like text
    ax_summary = fig.add_subplot(gs[3, :])
    ax_summary.axis("off")
    summary_text = (
        "Review focus:\n"
        "Low-risk case: dispersed but selective attention; check for preserved glandular architecture and orderly cellular arrangement.\n"
        "High-risk case: denser or more continuous attention; check for tumor-rich areas, nuclear hyperchromasia, dense cellularity and architectural disorder.\n"
        "Main question: Do the high-attention regions correspond to histopathologically meaningful areas?"
    )
    ax_summary.text(
        0.02, 0.95,
        summary_text,
        ha="left",
        va="top",
        fontsize=12,
        linespacing=1.5
    )

    ax_footer = fig.add_subplot(gs[4, :])
    ax_footer.axis("off")
    ax_footer.text(
        0.5, 0.5,
        "Warmer colors indicate higher attention weights.",
        ha="center",
        va="center",
        fontsize=10
    )

    fig.savefig(str(out_prefix) + ".png", bbox_inches="tight")
    fig.savefig(str(out_prefix) + ".pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_prefix}.png")
    print(f"Saved: {out_prefix}.pdf")


def make_review_form(out_csv):
    rows = []
    cases = ["Low-risk", "High-risk"]
    branches = ["Clinical-guided", "Cell-guided"]
    ranks = [1, 2, 3, 4, 5]

    for case in cases:
        for branch in branches:
            for rank in ranks:
                rows.append({
                    "Case": case,
                    "Branch": branch,
                    "Patch rank": rank,
                    "Tumor-rich area (Y/N)": "",
                    "Preserved glandular architecture (Y/N)": "",
                    "Nuclear hyperchromasia (Y/N)": "",
                    "Dense cellularity (Y/N)": "",
                    "Architectural disorder/heterogeneity (Y/N)": "",
                    "Artifact or non-informative region (Y/N)": "",
                    "Pathologist comments": "",
                })

    ensure_dir(Path(out_csv).parent)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {out_csv}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--low_dir", required=True)
    parser.add_argument("--low_id", required=True)

    parser.add_argument("--high_dir", required=True)
    parser.add_argument("--high_id", required=True)

    parser.add_argument("--out_dir", required=True)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    make_case_board(
        case_dir=args.low_dir,
        case_id=args.low_id,
        risk_label="Low-risk representative case",
        out_prefix=out_dir / "low_risk_review_board"
    )

    make_case_board(
        case_dir=args.high_dir,
        case_id=args.high_id,
        risk_label="High-risk representative case",
        out_prefix=out_dir / "high_risk_review_board"
    )

    make_comparison_board(
        low_dir=args.low_dir,
        low_id=args.low_id,
        high_dir=args.high_dir,
        high_id=args.high_id,
        out_prefix=out_dir / "comparison_board"
    )

    make_review_form(out_dir / "pathologist_review_form.csv")


if __name__ == "__main__":
    main()
