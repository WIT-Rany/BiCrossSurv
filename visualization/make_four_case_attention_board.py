# -*- coding: utf-8 -*-
"""
Make high-resolution review boards for 2 low-risk and 2 high-risk BiCrossSurv cases.

Input:
    four already-generated single-case panel PNGs

Output:
    1) four single-case review boards (png/pdf)
    2) one combined 2x2 review board (png/pdf)

Important:
    This script does NOT create Top-10 patches by itself.
    It only lays out the input panel images clearly.
    If your input panel images already contain Top-10 patches,
    the output will also show Top-10 patches clearly.

Example:
python make_four_case_attention_board.py \
    --low1 outcome/final_interpretability_panels/P001_panel.png \
    --low2 outcome/final_interpretability_panels/P002_panel.png \
    --high1 outcome/final_interpretability_panels/P003_panel.png \
    --high2 outcome/final_interpretability_panels/P004_panel.png \
    --out_dir attention_review/output_four_cases \
    --dpi 600
"""

import argparse
from pathlib import Path
from PIL import Image, ImageChops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find image: {path}")
    return Image.open(path).convert("RGB")


def crop_white_margin(img, tolerance=12, pad=20):
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    diff = diff.point(lambda p: 255 if p > tolerance else 0)
    bbox = diff.getbbox()
    if bbox is None:
        return img
    left, upper, right, lower = bbox
    left = max(0, left - pad)
    upper = max(0, upper - pad)
    right = min(img.size[0], right + pad)
    lower = min(img.size[1], lower + pad)
    return img.crop((left, upper, right, lower))


def prepare_panel(path):
    img = load_image(path)
    img = crop_white_margin(img, tolerance=12, pad=24)
    return img


def show_img(ax, img, title):
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=10)


def save_single_case_board(img, title, subtitle, questions, out_png, out_pdf, dpi=600):
    fig = plt.figure(figsize=(16, 12), dpi=dpi)

    ax_title = fig.add_axes([0.03, 0.92, 0.94, 0.06])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5, title,
        ha="center", va="center",
        fontsize=22, fontweight="bold"
    )

    ax_sub = fig.add_axes([0.05, 0.875, 0.90, 0.04])
    ax_sub.axis("off")
    ax_sub.text(
        0.5, 0.5, subtitle,
        ha="center", va="center",
        fontsize=12
    )

    ax_img = fig.add_axes([0.04, 0.24, 0.92, 0.62])
    ax_img.imshow(img)
    ax_img.axis("off")

    ax_q = fig.add_axes([0.06, 0.05, 0.88, 0.15])
    ax_q.axis("off")
    ax_q.text(0.0, 0.95, "Questions for expert review", fontsize=14, fontweight="bold", va="top")

    y = 0.75
    for i, q in enumerate(questions, 1):
        ax_q.text(0.02, y, f"{i}. {q}", fontsize=12, va="top", wrap=True)
        y -= 0.20

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def save_combined_board(low1, low2, high1, high2,
                        low1_title, low2_title, high1_title, high2_title,
                        out_png, out_pdf, dpi=600):
    fig = plt.figure(figsize=(24, 20), dpi=dpi)

    ax_title = fig.add_axes([0.03, 0.95, 0.94, 0.04])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "BiCrossSurv attention-map review board: two low-risk and two high-risk representative cases",
        ha="center", va="center",
        fontsize=24, fontweight="bold"
    )

    ax_group1 = fig.add_axes([0.04, 0.90, 0.92, 0.03])
    ax_group1.axis("off")
    ax_group1.text(
        0.5, 0.5, "Low-risk representative cases",
        ha="center", va="center",
        fontsize=18, fontweight="bold", color="navy"
    )

    ax1 = fig.add_axes([0.04, 0.58, 0.43, 0.28])
    show_img(ax1, low1, low1_title)

    ax2 = fig.add_axes([0.53, 0.58, 0.43, 0.28])
    show_img(ax2, low2, low2_title)

    ax_group2 = fig.add_axes([0.04, 0.49, 0.92, 0.03])
    ax_group2.axis("off")
    ax_group2.text(
        0.5, 0.5, "High-risk representative cases",
        ha="center", va="center",
        fontsize=18, fontweight="bold", color="darkred"
    )

    ax3 = fig.add_axes([0.04, 0.17, 0.43, 0.28])
    show_img(ax3, high1, high1_title)

    ax4 = fig.add_axes([0.53, 0.17, 0.43, 0.28])
    show_img(ax4, high2, high2_title)

    ax_q = fig.add_axes([0.05, 0.03, 0.90, 0.10])
    ax_q.axis("off")
    review_text = (
        "Review focus:\n"
        "1. Do the high-attention regions correspond to diagnostically meaningful tissue or tumor areas?\n"
        "2. In low-risk cases, do the attended regions show relatively preserved glandular architecture or more orderly cellular arrangement?\n"
        "3. In high-risk cases, do the attended regions show hyperchromasia, dense cellularity, architectural disorder, or local heterogeneity?\n"
        "4. Are any non-informative regions, artifacts, tissue edges, or background areas receiving high attention?\n"
        "5. Do the selected top patches support the biological plausibility of the model's risk prediction?"
    )
    ax_q.text(
        0.0, 1.0, review_text,
        ha="left", va="top",
        fontsize=12, linespacing=1.4
    )

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low1", required=True, help="Path to low-risk case 1 panel png")
    parser.add_argument("--low2", required=True, help="Path to low-risk case 2 panel png")
    parser.add_argument("--high1", required=True, help="Path to high-risk case 1 panel png")
    parser.add_argument("--high2", required=True, help="Path to high-risk case 2 panel png")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--dpi", type=int, default=600, help="Figure DPI, e.g. 600")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    low1_img = prepare_panel(args.low1)
    low2_img = prepare_panel(args.low2)
    high1_img = prepare_panel(args.high1)
    high2_img = prepare_panel(args.high2)

    low_questions = [
        "Are the high-attention regions histopathologically meaningful?",
        "Do these regions correspond to preserved glandular architecture or relatively orderly cellular arrangement?",
        "Are any non-informative regions, edges, or artifacts receiving high attention?",
        "Do the top attended patches support a low-risk interpretation?"
    ]

    high_questions = [
        "Are the high-attention regions located in diagnostically meaningful tumor-rich or atypical areas?",
        "Do these regions show hyperchromasia, dense cellularity, architectural disorder, or local heterogeneity?",
        "Are any non-informative regions, edges, or artifacts receiving high attention?",
        "Do the top attended patches support a high-risk interpretation?"
    ]

    save_single_case_board(
        low1_img,
        "Low-risk representative case 1: BiCrossSurv attention map",
        Path(args.low1).name,
        low_questions,
        out_dir / "low_risk_case1_review.png",
        out_dir / "low_risk_case1_review.pdf",
        dpi=args.dpi
    )

    save_single_case_board(
        low2_img,
        "Low-risk representative case 2: BiCrossSurv attention map",
        Path(args.low2).name,
        low_questions,
        out_dir / "low_risk_case2_review.png",
        out_dir / "low_risk_case2_review.pdf",
        dpi=args.dpi
    )

    save_single_case_board(
        high1_img,
        "High-risk representative case 1: BiCrossSurv attention map",
        Path(args.high1).name,
        high_questions,
        out_dir / "high_risk_case1_review.png",
        out_dir / "high_risk_case1_review.pdf",
        dpi=args.dpi
    )

    save_single_case_board(
        high2_img,
        "High-risk representative case 2: BiCrossSurv attention map",
        Path(args.high2).name,
        high_questions,
        out_dir / "high_risk_case2_review.png",
        out_dir / "high_risk_case2_review.pdf",
        dpi=args.dpi
    )

    save_combined_board(
        low1=low1_img,
        low2=low2_img,
        high1=high1_img,
        high2=high2_img,
        low1_title=f"Low-risk case 1\n{Path(args.low1).stem}",
        low2_title=f"Low-risk case 2\n{Path(args.low2).stem}",
        high1_title=f"High-risk case 1\n{Path(args.high1).stem}",
        high2_title=f"High-risk case 2\n{Path(args.high2).stem}",
        out_png=out_dir / "combined_2low_2high_review_board.png",
        out_pdf=out_dir / "combined_2low_2high_review_board.pdf",
        dpi=args.dpi
    )

    print("\nDone.")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()

