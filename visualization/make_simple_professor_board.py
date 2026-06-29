# -*- coding: utf-8 -*-
import os
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

def load_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find image: {path}")
    return Image.open(path).convert("RGB")

def show_img(ax, path, title):
    img = load_image(path)
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=8)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--low_panel", required=True)
    parser.add_argument("--high_panel", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(18, 10), dpi=300)
    gs = GridSpec(
        3, 2,
        figure=fig,
        height_ratios=[0.25, 3.2, 0.8],
        hspace=0.25,
        wspace=0.18
    )

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.5, 0.5,
        "Pathologist review of BiCrossSurv attention maps",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold"
    )

    ax_low = fig.add_subplot(gs[1, 0])
    ax_high = fig.add_subplot(gs[1, 1])

    show_img(ax_low, args.low_panel, "Low-risk representative case")
    show_img(ax_high, args.high_panel, "High-risk representative case")

    ax_q = fig.add_subplot(gs[2, :])
    ax_q.axis("off")
    questions = (
        "Questions for pathologist review:\n"
        "1. Are the high-attention regions located in diagnostically meaningful tumor or tissue regions?\n"
        "2. Do high-risk attention regions show nuclear hyperchromasia, dense cellularity, architectural disorder or local heterogeneity?\n"
        "3. Do low-risk attention regions correspond to relatively preserved glandular architecture or orderly cellular arrangement?\n"
        "4. Are there any artifacts, tissue edges or non-informative regions receiving high attention?"
    )
    ax_q.text(
        0.02, 0.95,
        questions,
        ha="left",
        va="top",
        fontsize=12,
        linespacing=1.45
    )

    out_png = os.path.join(args.out_dir, "professor_attention_review_board.png")
    out_pdf = os.path.join(args.out_dir, "professor_attention_review_board.pdf")

    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", out_png)
    print("Saved:", out_pdf)

if __name__ == "__main__":
    main()
