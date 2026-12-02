#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Automated tissue masking and patch QC; see docs/wsi_preprocessing.md."""

import argparse
import csv
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import cv2

try:
    import openslide  # type: ignore
except Exception as e:
    raise RuntimeError(
        "OpenSlide not available. Install openslide runtime + openslide-python.\n"
        "Conda: conda install -c conda-forge openslide openslide-python\n"
        f"Original import error: {e}"
    )

TIFF_EXTS = {".tif", ".tiff"}


def find_largest_tiff(case_dir: Path) -> Optional[Path]:
    'Select the largest TIFF by file size in one patient directory.'
    tiffs = [p for p in case_dir.iterdir() if p.is_file() and p.suffix.lower() in TIFF_EXTS]
    if not tiffs:
        return None
    tiffs.sort(key=lambda p: p.stat().st_size, reverse=True)
    return tiffs[0]


def build_tissue_mask(slide: "openslide.OpenSlide",
                      thumb_max_size: int = 2048,
                      min_component_area: int = 500) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    'Build an HSV saturation Otsu mask, then clean components on the thumbnail.'
    w, h = slide.dimensions
    scale = min(thumb_max_size / float(max(w, h)), 1.0)
    tW, tH = max(1, int(w * scale)), max(1, int(h * scale))

    thumb = slide.get_thumbnail((tW, tH))  # PIL Image
    thumb_rgb = np.array(thumb)[:, :, :3]
    thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)

    hsv = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    _, m = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.THRESH_BINARY, k, iterations=0) if m is None else m
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    num, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(m, dtype=np.uint8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
            out[lab == i] = 255

    return out, (w, h), (tW, tH)


def candidate_coords_from_mask(mask_bin: np.ndarray,
                               slide_wh: Tuple[int, int],
                               thumb_wh: Tuple[int, int],
                               ps0: int,
                               stride0: int,
                               tissue_ratio_th: float) -> List[Tuple[int, int, float]]:
    'Map thumbnail-grid candidates to level-zero coordinates with rounding.'
    w, h = slide_wh
    tW, tH = thumb_wh
    sx = tW / float(w)
    sy = tH / float(h)

    ps_tW = max(1, int(round(ps0 * sx)))
    ps_tH = max(1, int(round(ps0 * sy)))
    st_tW = max(1, int(round(stride0 * sx)))
    st_tH = max(1, int(round(stride0 * sy)))

    max_tx = max(0, tW - ps_tW)
    max_ty = max(0, tH - ps_tH)

    candidates: List[Tuple[int, int, float]] = []
    mb = mask_bin
    for ty in range(0, max_ty + 1, st_tH):
        y1 = ty + ps_tH
        row = mb[ty:y1, :]
        for tx in range(0, max_tx + 1, st_tW):
            x1 = tx + ps_tW
            region = row[:, tx:x1]
            tr = float((region > 0).mean()) if region.size > 0 else 0.0
            if tr < tissue_ratio_th:
                continue
            x0 = int(round(tx / sx)) if sx > 0 else 0
            y0 = int(round(ty / sy)) if sy > 0 else 0
            candidates.append((x0, y0, tr))
    return candidates


def qc_patch(patch_rgb: np.ndarray, lap_var_th: float, std_th: float) -> Tuple[bool, float, float]:
    'Measure Laplacian variance and grayscale standard deviation on RGB pixels.'
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    var_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    std_gray = float(gray.std())
    ok = (var_lap >= lap_var_th) and (std_gray >= std_th)
    return ok, var_lap, std_gray


def main():
    'Extract one patient with explicit input/output paths and a retained-patch CSV.'
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsi_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--case_id", type=str, required=True)

    ap.add_argument("--patch_size", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--level", type=int, default=0)

    ap.add_argument("--thumb_max_size", type=int, default=2048)
    ap.add_argument("--min_component_area", type=int, default=500)

    ap.add_argument("--tissue_ratio_th", type=float, default=0.5)
    ap.add_argument("--lap_var_th", type=float, default=80.0)
    ap.add_argument("--std_th", type=float, default=10.0)

    ap.add_argument("--jpeg_quality", type=int, default=80)
    ap.add_argument("--sample_mode", choices=["grid", "random"], default="grid")
    ap.add_argument("--random_patches", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save_debug", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    wsi_root = Path(args.wsi_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index_parts").mkdir(parents=True, exist_ok=True)

    case_dir = wsi_root / args.case_id
    if not case_dir.exists():
        print(f"[SKIP] case not found: {case_dir}", flush=True)
        return

    largest = find_largest_tiff(case_dir)
    if largest is None:
        print(f"[SKIP] no tiff: {args.case_id}", flush=True)
        return

    slide_stem = largest.stem
    slide_out_dir = out_dir / args.case_id / slide_stem
    if args.resume and slide_out_dir.exists() and any(slide_out_dir.glob("*.jpg")):
        print(f"[SKIP] resume_exists: {args.case_id}", flush=True)
        return

    print(f"[START] {args.case_id} -> {largest.name}", flush=True)

    slide = openslide.OpenSlide(str(largest))
    w0, h0 = slide.dimensions
    level = args.level if 0 <= args.level < slide.level_count else 0
    downsample = float(slide.level_downsamples[level])

    ps0 = int(round(args.patch_size * downsample))
    stride0 = int(round(args.stride * downsample))

    mask_bin, slide_wh, thumb_wh = build_tissue_mask(
        slide, thumb_max_size=args.thumb_max_size, min_component_area=args.min_component_area
    )

    if args.save_debug:
        dbg_dir = out_dir / args.case_id / slide_stem
        dbg_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dbg_dir / "debug_tissue_mask.png"), mask_bin)

    candidates = candidate_coords_from_mask(
        mask_bin, slide_wh, thumb_wh, ps0, stride0, args.tissue_ratio_th
    )

    if args.sample_mode == "random" and len(candidates) > args.random_patches:
        idx = rng.choice(len(candidates), size=args.random_patches, replace=False)
        candidates = [candidates[i] for i in idx]

    slide_out_dir.mkdir(parents=True, exist_ok=True)

    part_csv = out_dir / "index_parts" / f"{args.case_id}__{slide_stem}.csv"
    kept_after_tissue = 0
    saved = 0

    with part_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "case_id", "slide_path", "slide_stem", "level",
            "x", "y", "patch_size",
            "tissue_ratio", "var_lap", "std_gray",
            "saved_path"
        ])

        for x0, y0, tr in candidates:
            if x0 < 0 or y0 < 0 or x0 + ps0 > w0 or y0 + ps0 > h0:
                continue
            kept_after_tissue += 1

            region = slide.read_region((int(x0), int(y0)), level, (args.patch_size, args.patch_size))
            patch_rgb = np.array(region)[:, :, :3]
            ok, var_lap, std_gray = qc_patch(patch_rgb, args.lap_var_th, args.std_th)
            if not ok:
                continue

            fn = f"x{x0:06d}_y{y0:06d}.jpg"
            saved_path = str((slide_out_dir / fn).as_posix())
            bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(saved_path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])

            writer.writerow([
                args.case_id, str(largest), slide_stem, level,
                int(x0), int(y0), int(args.patch_size),
                f"{tr:.6f}", f"{var_lap:.6f}", f"{std_gray:.6f}",
                saved_path
            ])
            saved += 1

    slide.close()
    print(f"[DONE ] {args.case_id} kept(after tissue)={kept_after_tissue} saved(after QC)={saved}", flush=True)


if __name__ == "__main__":
    main()
