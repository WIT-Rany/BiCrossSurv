# -*- coding: utf-8 -*-
import os
import argparse
from pathlib import Path
from PIL import Image, ImageChops
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def crop_white_margin(img, bg=(255, 255, 255), tolerance=12):
    """
    Automatically crop large white margins.
    """
    img = img.convert("RGB")
    bg_img = Image.new("RGB", img.size, bg)
    diff = ImageChops.difference(img, bg_img)

    # amplify small differences
    diff = diff.point(lambda p: 255 if p > tolerance else 0)
    bbox = diff.getbbox()

    if bbox is None:
        return img

    left, upper, right, lower = bbox
    pad = 20
    left = max(left - pad, 0)
    upper = max(upper - pad, 0)
    right = min(right + pad, img.size[0])
    lower = min(lower + pad, img.size[1])

    return img.crop((left, upper, right, lower))


def load_panel(path, crop=True):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find image: {path}")
    img = Image.open(path).convert("RGB")
    if crop:
        img = crop_white_margin(img)
    return img


def add_panel(ax, path, title):
    img = load_panel(path, crop=True)
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", pad=10)


def add_question_box(ax, risk_type):
    ax.axis("off")

    if risk_type == "low":
        questions = [
            "Are high-attention regions diagnostically meaningful?",
            "Do these regions correspond to preserved glandular architecture or relatively orderly cellular arrangement?",
            "Are there any artifacts, tissue edges or non-informative regions receiving high attention?",
            "How should these attended regions be described pathologically?"
        ]
        title = "Questions for low-risk case review"
    elif risk_type == "high":
        questions = [
            "Are high-attention regions tumor-rich or diagnostically meaningful?",
            "Do these regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?",
            "Are these regions consistent with aggressive histological patterns?",
            "How should these attended regions be described pathologically?"
        ]
        title = "Questions for high-risk case review"
    else:
        questions = [
            "Do low- and high-risk cases show different attention patterns?",
            "Are high-risk attention regions more tumor-rich or structurally heterogeneous?",
            "Are low-risk attention regions more organized or less atypical?",
            "Are the attention patterns reasonable from a pathologist's perspective?"
        ]
        title = "Questions for comparative review"

    ax.text(
        0.02, 0.95,
        title,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold"
    )

    y = 0.78
    for i, q in enumerate(questions, 1):
        ax.text(
            0.04, y,
            f"{i}. {q}",
            ha="left",
            va="top",
            fontsize=12,
            wrap=True
        )
        y -= 0.18


def make_single_case_board(panel_path, title, risk_type, out_path):
    fig = plt.figure(figsize=(16, 10), dpi=300)
    gs = GridSpec(
        3, 1,
        height_ratios=[0.12, 0.72, 0.16],
        hspace=0.12
    )

    ax_title = fig.add_subplot(gs[0, 0])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        title,
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold"
    )

    ax_img = fig.add_subplot(gs[1, 0])
    img = load_panel(panel_path, crop=True)
    ax_img.imshow(img)
    ax_img.axis("off")

    ax_q = fig.add_subplot(gs[2, 0])
    add_question_box(ax_q, risk_type)

    fig.savefig(out_path + ".png", bbox_inches="tight")
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out_path + ".png")
    print("Saved:", out_path + ".pdf")


def make_comparison_board(low_panel, high_panel, out_path):
    fig = plt.figure(figsize=(18, 11), dpi=300)
    gs = GridSpec(
        3, 2,
        height_ratios=[0.12, 0.72, 0.16],
        hspace=0.12,
        wspace=0.08
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "Comparison of BiCrossSurv attention patterns",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold"
    )

    ax_low = fig.add_subplot(gs[1, 0])
    add_panel(ax_low, low_panel, "Low-risk representative case")

    ax_high = fig.add_subplot(gs[1, 1])
    add_panel(ax_high, high_panel, "High-risk representative case")

    ax_q = fig.add_subplot(gs[2, :])
    add_question_box(ax_q, "compare")

    fig.savefig(out_path + ".png", bbox_inches="tight")
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out_path + ".png")
    print("Saved:", out_path + ".pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low_panel", required=True)
    parser.add_argument("--high_panel", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    make_single_case_board(
        panel_path=args.low_panel,
        title="Low-risk representative case: BiCrossSurv attention map",
        risk_type="low",
        out_path=os.path.join(args.out_dir, "low_risk_professor_board")
    )

    make_single_case_board(
        panel_path=args.high_panel,
        title="High-risk representative case: BiCrossSurv attention map",
        risk_type="high",
        out_path=os.path.join(args.out_dir, "high_risk_professor_board")
    )

    make_comparison_board(
        low_panel=args.low_panel,
        high_panel=args.high_panel,
        out_path=os.path.join(args.out_dir, "comparison_professor_board")
    )


if __name__ == "__main__":
    main()
