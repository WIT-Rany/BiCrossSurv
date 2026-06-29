# -*- coding: utf-8 -*-
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Rectangle
from PIL import Image

try:
    import openslide
except Exception:
    openslide = None

try:
    import pyvips
except Exception:
    pyvips = None


PATCH_SIZE = 256
BG = "white"


class SlideReader:
    """
    OpenSlide first; if unsupported, fallback to pyvips.
    """
    def __init__(self, path):
        self.path = str(Path(path).absolute())
        self.backend = None
        self.osr = None
        self.vips_img = None

        if openslide is not None:
            try:
                self.osr = openslide.OpenSlide(self.path)
                self.backend = "openslide"
                self.dimensions = self.osr.dimensions
                print(f"[INFO] Opened by OpenSlide: {self.path}")
                return
            except Exception as e:
                print(f"[WARN] OpenSlide failed, fallback to pyvips: {e}")

        if pyvips is None:
            raise ImportError(
                "OpenSlide failed and pyvips is not installed. "
                "Please run: conda install -c conda-forge pyvips libvips -y"
            )

        self.vips_img = pyvips.Image.new_from_file(self.path, access="random")
        self.backend = "pyvips"
        self.dimensions = (self.vips_img.width, self.vips_img.height)
        print(f"[INFO] Opened by pyvips: {self.path}")
        print(f"[INFO] Image size: {self.dimensions}")

    def get_thumbnail(self, max_dim=2200):
        w, h = self.dimensions

        if self.backend == "openslide":
            scale = max(w, h) / float(max_dim)
            tw = max(1, int(round(w / scale)))
            th = max(1, int(round(h / scale)))
            return self.osr.get_thumbnail((tw, th)).convert("RGB")

        scale = max_dim / float(max(w, h))
        if scale >= 1:
            img = self.vips_img
        else:
            img = self.vips_img.resize(scale)

        return vips_to_pil(img)

    def read_region(self, xy, level, size):
        x, y = xy
        w, h = size

        if self.backend == "openslide":
            return self.osr.read_region((int(x), int(y)), 0, (int(w), int(h))).convert("RGB")

        crop = self.vips_img.crop(int(x), int(y), int(w), int(h))
        return vips_to_pil(crop)

    def close(self):
        if self.osr is not None:
            self.osr.close()


def vips_to_pil(img):
    """
    Convert pyvips image to PIL RGB.
    """
    if img.bands == 1:
        img = img.colourspace("srgb")
    elif img.bands >= 3:
        img = img.extract_band(0, n=3)
    else:
        img = img.colourspace("srgb")

    arr = np.ndarray(
        buffer=img.write_to_memory(),
        dtype=np.uint8,
        shape=[img.height, img.width, img.bands]
    )
    arr = arr.copy()

    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    return Image.fromarray(arr).convert("RGB")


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
            # 优先选择 默认_Extended.tif
            ext_hits = [h for h in hits if "默认_Extended" in h.name]
            if ext_hits:
                return ext_hits[0]
            return hits[0]
    raise FileNotFoundError(f"Cannot find WSI for {pid} under {wsi_root}")


def get_thumbnail_and_scale(slide, max_dim=2200):
    w, h = slide.dimensions
    thumb = slide.get_thumbnail(max_dim=max_dim)
    thumb_w, thumb_h = thumb.size
    return thumb, (thumb_w / w), (thumb_h / h)


def make_overlay_image(slide, df, score_col, max_dim=2200, alpha=0.58, cmap_name="turbo"):
    thumb, sx, sy = get_thumbnail_and_scale(slide, max_dim=max_dim)

    fig_w = thumb.size[0] / 100.0
    fig_h = thumb.size[1] / 100.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=100)
    ax.imshow(np.asarray(thumb))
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
            edgecolor="none",
            alpha=alpha
        ))

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    out = buf[:, :, :3].copy()
    plt.close(fig)

    return Image.fromarray(out).convert("RGB")


def crop_patch(slide, x, y, patch_size=PATCH_SIZE):
    return slide.read_region((int(x), int(y)), 0, (patch_size, patch_size)).convert("RGB")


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


def render_case_board(
    pid,
    risk_label,
    slide_path,
    csv_path,
    out_png,
    out_pdf=None,
    topk=10,
    max_dim=2200,
    dpi=500
):
    slide = SlideReader(slide_path)
    df = pd.read_csv(csv_path)

    required_cols = [
        "x",
        "y",
        "clinical_guided_percentile",
        "cell_guided_percentile"
    ]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in {csv_path}")

    thumb, _, _ = get_thumbnail_and_scale(slide, max_dim=max_dim)
    clinical_overlay = make_overlay_image(slide, df, "clinical_guided_percentile", max_dim=max_dim)
    cell_overlay = make_overlay_image(slide, df, "cell_guided_percentile", max_dim=max_dim)

    top_clin = get_topk_patches(slide, df, "clinical_guided_percentile", topk=topk)
    top_cell = get_topk_patches(slide, df, "cell_guided_percentile", topk=topk)

    fig = plt.figure(figsize=(24, 15), facecolor=BG)
    outer = fig.add_gridspec(3, 1, height_ratios=[3.0, 1.6, 1.6], hspace=0.30)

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

    fig.text(
        0.5,
        0.425,
        f"Top {topk} clinical-guided patches",
        ha="center",
        va="bottom",
        fontsize=15,
        fontweight="bold"
    )

    row3 = outer[2].subgridspec(1, topk, wspace=0.06)
    for i, (rank, patch, score) in enumerate(top_cell):
        ax = fig.add_subplot(row3[0, i])
        add_pil_to_axis(ax, patch, f"Top {rank}")

    fig.text(
        0.5,
        0.120,
        f"Top {topk} cell-guided patches",
        ha="center",
        va="bottom",
        fontsize=15,
        fontweight="bold"
    )

    fig.suptitle(
        f"{risk_label} representative case: BiCrossSurv attention map",
        fontsize=22,
        fontweight="bold",
        y=0.985
    )

    note = (
        f"Patient ID: {pid}\n"
        f"Patch size: {PATCH_SIZE} × {PATCH_SIZE}\n"
        f"Top patches per attention map: {topk}\n"
        f"Warmer colors indicate higher attention weights.\n"
        f"Slide backend: {slide.backend}"
    )
    fig.text(0.015, 0.51, note, fontsize=12, va="top")

    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.04)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor=BG)
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", facecolor=BG)

    plt.close(fig)
    slide.close()


def stitch_four_boards(image_paths, out_png, out_pdf=None, dpi=300):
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
    fig.suptitle(
        "BiCrossSurv attention review board: 2 low-risk and 2 high-risk representative cases",
        fontsize=24,
        fontweight="bold",
        y=0.995
    )

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", facecolor="white")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--wsi_root", required=True)
    parser.add_argument("--attn_root", required=True)
    parser.add_argument("--low_ids", nargs=2, required=True)
    parser.add_argument("--high_ids", nargs=2, required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=500)
    parser.add_argument("--max_dim", type=int, default=2200)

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