# -*- coding: utf-8 -*-
import os
import argparse
from pathlib import Path
from PIL import Image, ImageChops
import matplotlib.pyplot as plt


def crop_white_margin(img, bg=(255, 255, 255), tolerance=12, pad=15):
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


def make_fullscreen_panel(panel_path, title, out_path):
    img = load_panel(panel_path)

    fig = plt.figure(figsize=(16, 9), dpi=300)

    # Title area
    ax_title = fig.add_axes([0.02, 0.90, 0.96, 0.08])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        title,
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold"
    )

    # Image area: maximize panel display
    ax_img = fig.add_axes([0.02, 0.05, 0.96, 0.84])
    ax_img.imshow(img)
    ax_img.axis("off")

    fig.savefig(out_path + ".png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path + ".pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", out_path + ".png")
    print("Saved:", out_path + ".pdf")


def make_question_slide(out_path):
    fig = plt.figure(figsize=(16, 9), dpi=300)
    ax = fig.add_axes([0.06, 0.08, 0.88, 0.84])
    ax.axis("off")

    ax.text(
        0.5, 0.95,
        "Questions for pathologist review",
        ha="center",
        va="top",
        fontsize=26,
        fontweight="bold"
    )

    questions = [
        "1. Are the high-attention regions located in diagnostically meaningful tumor or tissue regions?",
        "2. For the high-risk case, do these regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?",
        "3. For the low-risk case, do these regions correspond to relatively preserved glandular architecture or orderly cellular arrangement?",
        "4. Are there any artifacts, tissue edges or non-informative regions receiving high attention?",
        "5. Which pathological terms should be used to describe these attended regions more accurately?"
    ]

    y = 0.78
    for q in questions:
        ax.text(
            0.05, y,
            q,
            ha="left",
            va="top",
            fontsize=18,
            wrap=True
        )
        y -= 0.13

    fig.savefig(out_path + ".png", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_path + ".pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print("Saved:", out_path + ".png")
    print("Saved:", out_path + ".pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low_panel", required=True)
    parser.add_argument("--high_panel", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fullscreen_panel(
        args.low_panel,
        "Low-risk representative case: BiCrossSurv attention map",
        str(out_dir / "low_risk_fullscreen")
    )

    make_fullscreen_panel(
        args.high_panel,
        "High-risk representative case: BiCrossSurv attention map",
        str(out_dir / "high_risk_fullscreen")
    )

    make_question_slide(
        str(out_dir / "pathologist_review_questions")
    )


if __name__ == "__main__":
    main()
