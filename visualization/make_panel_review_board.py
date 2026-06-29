# -*- coding: utf-8 -*-
import os
import argparse
from pathlib import Path
from PIL import Image, ImageChops
import matplotlib.pyplot as plt


def crop_white_margin(img, bg=(255, 255, 255), tolerance=12, pad=20):
    img = img.convert("RGB")
    bg_img = Image.new("RGB", img.size, bg)
    diff = ImageChops.difference(img, bg_img)
    diff = diff.point(lambda p: 255 if p > tolerance else 0)
    bbox = diff.getbbox()
    if bbox is None:
        return img

    left, upper, right, lower = bbox
    left = max(left - pad, 0)
    upper = max(upper - pad, 0)
    right = min(right + pad, img.size[0])
    lower = min(lower + pad, img.size[1])
    return img.crop((left, upper, right, lower))


def load_panel(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find image: {path}")
    img = Image.open(path).convert("RGB")
    return crop_white_margin(img)


def make_single_board(panel_path, title, question_title, questions, out_base):
    img = load_panel(panel_path)

    fig = plt.figure(figsize=(18, 11), dpi=300)

    ax_title = fig.add_axes([0.03, 0.91, 0.94, 0.07])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        title,
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold"
    )

    ax_img = fig.add_axes([0.03, 0.24, 0.94, 0.66])
    ax_img.imshow(img)
    ax_img.axis("off")

    ax_q = fig.add_axes([0.05, 0.04, 0.90, 0.17])
    ax_q.axis("off")
    ax_q.text(
        0.0, 0.95,
        question_title,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold"
    )

    y = 0.72
    for i, q in enumerate(questions, 1):
        ax_q.text(
            0.02, y,
            f"{i}. {q}",
            ha="left",
            va="top",
            fontsize=12,
            wrap=True
        )
        y -= 0.20

    fig.savefig(out_base + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_base + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", out_base + ".png")
    print("Saved:", out_base + ".pdf")


def make_comparison_board(low_panel, high_panel, out_base):
    low_img = load_panel(low_panel)
    high_img = load_panel(high_panel)

    fig = plt.figure(figsize=(24, 13), dpi=300)

    ax_title = fig.add_axes([0.03, 0.91, 0.94, 0.07])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "Pathologist review of BiCrossSurv attention maps",
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold"
    )

    ax_low = fig.add_axes([0.03, 0.28, 0.45, 0.60])
    ax_low.imshow(low_img)
    ax_low.axis("off")
    ax_low.set_title("Low-risk representative case", fontsize=18, fontweight="bold", pad=10)

    ax_high = fig.add_axes([0.52, 0.28, 0.45, 0.60])
    ax_high.imshow(high_img)
    ax_high.axis("off")
    ax_high.set_title("High-risk representative case", fontsize=18, fontweight="bold", pad=10)

    ax_q = fig.add_axes([0.05, 0.05, 0.90, 0.18])
    ax_q.axis("off")
    text = (
        "Questions for pathologist review:\n"
        "1. Are the high-attention regions located in diagnostically meaningful tumor or tissue regions?\n"
        "2. Do high-risk attention regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?\n"
        "3. Do low-risk attention regions correspond to relatively preserved glandular architecture or orderly cellular arrangement?\n"
        "4. Are there any artifacts, tissue edges or non-informative regions receiving high attention?"
    )
    ax_q.text(
        0.0, 0.95,
        text,
        ha="left",
        va="top",
        fontsize=13,
        linespacing=1.45
    )

    fig.savefig(out_base + ".png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_base + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", out_base + ".png")
    print("Saved:", out_base + ".pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low_panel", required=True)
    parser.add_argument("--high_panel", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_single_board(
        panel_path=args.low_panel,
        title="Low-risk representative case: BiCrossSurv attention map",
        question_title="Questions for low-risk case review",
        questions=[
            "Are high-attention regions diagnostically meaningful?",
            "Do these regions correspond to preserved glandular architecture or relatively orderly cellular arrangement?",
            "Are there any artifacts, tissue edges or non-informative regions receiving high attention?",
            "How should these attended regions be described histopathologically?"
        ],
        out_base=str(out_dir / "low_risk_review_board")
    )

    make_single_board(
        panel_path=args.high_panel,
        title="High-risk representative case: BiCrossSurv attention map",
        question_title="Questions for high-risk case review",
        questions=[
            "Are high-attention regions located in diagnostically meaningful tumor-rich areas?",
            "Do these regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?",
            "Are there any artifacts, tissue edges or non-informative regions receiving high attention?",
            "How should these attended regions be interpreted histopathologically?"
        ],
        out_base=str(out_dir / "high_risk_review_board")
    )

    make_comparison_board(
        low_panel=args.low_panel,
        high_panel=args.high_panel,
        out_base=str(out_dir / "comparison_review_board")
    )


if __name__ == "__main__":
    main()
