#!/usr/bin/env python3
"""Deterministic base export, chroma RGBA matting with spill decontamination,
and alpha-bounds inspection for YT Clean PWA studio artwork.

Uses Pillow, NumPy, and SciPy from the repo virtualenv (.venv/bin/python).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage


def _parse_bleed(raw: str) -> tuple[int, int, int]:
  parts = [int(p.strip()) for p in raw.split(",")]
  if len(parts) != 3 or any(c < 0 or c > 255 for c in parts):
    raise argparse.ArgumentTypeError(
        f"Invalid --bleed '{raw}'. Use R,G,B integers 0..255."
    )
  return (parts[0], parts[1], parts[2])


def _write_rgba_webp(rgba: np.ndarray, out_path: Path, quality: int) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  img = Image.fromarray(rgba, mode="RGBA")
  cwebp_bin = shutil.which("cwebp")
  if cwebp_bin:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
      tmp_png = Path(tmp.name)
    try:
      img.save(tmp_png, format="PNG")
      subprocess.run(
          [
              cwebp_bin,
              "-quiet",
              "-exact",
              "-q",
              str(quality),
              "-alpha_q",
              "100",
              str(tmp_png),
              "-o",
              str(out_path),
          ],
          check=True,
      )
    finally:
      tmp_png.unlink(missing_ok=True)
  else:
    img.save(
        out_path,
        format="WEBP",
        quality=quality,
        method=4,
        exact=True,
    )


def _resize_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
  src_w, src_h = img.size
  scale = max(target_w / src_w, target_h / src_h)
  new_w = max(target_w, round(src_w * scale))
  new_h = max(target_h, round(src_h * scale))
  resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
  left = (new_w - target_w) // 2
  top = (new_h - target_h) // 2
  return resized.crop((left, top, left + target_w, top + target_h))


def _resize_premultiplied_rgba(
    rgba: np.ndarray, target_w: int, target_h: int
) -> np.ndarray:
  h, w = rgba.shape[:2]
  if (w, h) == (target_w, target_h):
    return rgba
  alpha_f = rgba[:, :, 3:4].astype(np.float32) / 255.0
  premul = np.concatenate([rgba[:, :, :3].astype(np.float32) * alpha_f, rgba[:, :, 3:4].astype(np.float32)], axis=2)

  channels = []
  for idx in range(4):
    ch_img = Image.fromarray(np.clip(premul[:, :, idx], 0, 255).astype(np.uint8), mode="L")
    ch_resized = ch_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    channels.append(np.asarray(ch_resized, dtype=np.float32))

  out_a = np.clip(channels[3], 0.0, 255.0)
  denom = np.maximum(out_a / 255.0, 1e-4)
  out_rgb = np.stack(
      [np.clip(channels[c] / denom, 0.0, 255.0) for c in range(3)], axis=2
  )
  out = np.empty((target_h, target_w, 4), dtype=np.uint8)
  out[:, :, :3] = np.round(out_rgb).astype(np.uint8)
  out[:, :, 3] = np.round(out_a).astype(np.uint8)
  return out


def cmd_export_base(args: argparse.Namespace) -> None:
  src = Path(args.src)
  out = Path(args.out)
  with Image.open(src) as im:
    rgb = _resize_cover(im.convert("RGB"), args.width, args.height)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out, format="WEBP", quality=args.quality, method=5)
  size_kb = out.stat().st_size / 1024.0
  print(f"Exported base plate -> {out} ({args.width}x{args.height}, {size_kb:.1f} KB)")


def _sample_chroma_anchor(rgb_f: np.ndarray, key: str) -> np.ndarray:
  h, w = rgb_f.shape[:2]
  margin = max(8, min(h, w) // 48)
  top = rgb_f[:margin, :, :].reshape(-1, 3)
  bot = rgb_f[-margin:, :, :].reshape(-1, 3)
  left = rgb_f[:, :margin, :].reshape(-1, 3)
  right = rgb_f[:, -margin:, :].reshape(-1, 3)
  border = np.concatenate([top, bot, left, right], axis=0)

  r, g, b = border[:, 0], border[:, 1], border[:, 2]
  if key == "green":
    mask = (g - np.maximum(r, b)) > 0.18
  else:
    mask = (np.minimum(r, b) - g) > 0.16
  if np.count_nonzero(mask) < 32:
    return np.array([0.0, 1.0, 0.0] if key == "green" else [1.0, 0.0, 1.0], dtype=np.float32)
  return np.median(border[mask], axis=0).astype(np.float32)


def cmd_chroma(args: argparse.Namespace) -> None:
  src = Path(args.src)
  out = Path(args.out)
  key = args.key
  br, bg, bb = args.bleed

  with Image.open(src) as im:
    rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)

  h, w = rgb_u8.shape[:2]
  rgb_f = rgb_u8.astype(np.float32) / 255.0
  r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

  # 1) Chroma excess score & distance from border backdrop anchor
  anchor = _sample_chroma_anchor(rgb_f, key)
  if key == "green":
    excess = g - np.maximum(r, b)
    purity = (g - 0.5 * (r + b)) / np.maximum(g, 0.15)
  else:
    excess = np.minimum(r, b) - g
    bal_rb = 1.0 - np.abs(r - b)
    purity = np.clip((0.5 * (r + b) - g) * bal_rb, 0.0, 1.0)

  dist = np.linalg.norm(rgb_f - anchor[None, None, :], axis=2)
  # High chroma score => backdrop
  chroma_strength = np.clip(0.75 * excess + 0.30 * purity - 0.18 * np.clip(dist - 0.35, 0.0, 1.0), 0.0, 1.0)

  # Alpha = 1 where foreground, 0 where backdrop
  lo = args.soft_lo
  hi = args.soft_hi
  if hi <= lo:
    hi = lo + 0.05
  alpha_f = 1.0 - np.clip((chroma_strength - lo) / (hi - lo), 0.0, 1.0)
  alpha_u8 = np.round(alpha_f * 255.0).astype(np.uint8)

  # 2) Suppress tiny floating noise specs using connected components
  vis_mask = alpha_u8 > 14
  labeled, num_features = ndimage.label(vis_mask)
  if num_features > 0 and args.min_island > 0:
    counts = np.bincount(labeled.ravel())
    keep_labels = counts >= args.min_island
    keep_labels[0] = False
    clean_vis = keep_labels[labeled]
    alpha_u8 = np.where(clean_vis, alpha_u8, 0).astype(np.uint8)

  # 3) Edge spill suppression + nearest interior color decontamination
  work_rgb = rgb_u8.astype(np.float32)
  if key == "green":
    max_rb = np.maximum(work_rgb[:, :, 0], work_rgb[:, :, 2])
    spill_mask = alpha_u8 < 248
    work_rgb[spill_mask, 1] = np.minimum(work_rgb[spill_mask, 1], max_rb[spill_mask])
  else:
    g_ch = work_rgb[:, :, 1]
    spill_mask = alpha_u8 < 248
    # Pull excessive magenta fringe back toward neutral balanced channel
    cap = np.minimum(255.0, g_ch * 1.18 + 24.0)
    work_rgb[spill_mask, 0] = np.minimum(work_rgb[spill_mask, 0], cap[spill_mask])
    work_rgb[spill_mask, 2] = np.minimum(work_rgb[spill_mask, 2], cap[spill_mask])

  solid_mask = alpha_u8 >= 244
  if np.any(solid_mask):
    _, nearest_idx = ndimage.distance_transform_edt(~solid_mask, return_indices=True)
    nearest_rgb = work_rgb[nearest_idx[0], nearest_idx[1]]
    fringe_mask = (alpha_u8 > 0) & (alpha_u8 < 244)
    # Stronger interior replacement when alpha is low (halo rim)
    mix = np.clip((244.0 - alpha_u8.astype(np.float32)) / 244.0, 0.0, 0.92)[:, :, None]
    work_rgb = np.where(
        fringe_mask[:, :, None],
        work_rgb * (1.0 - mix) + nearest_rgb * mix,
        work_rgb,
    )

  # Clamp solid RGB for zero-alpha pixels to user bleed color
  zero_mask = alpha_u8 == 0
  work_rgb[zero_mask, 0] = br
  work_rgb[zero_mask, 1] = bg
  work_rgb[zero_mask, 2] = bb

  rgba = np.empty((h, w, 4), dtype=np.uint8)
  rgba[:, :, :3] = np.round(np.clip(work_rgb, 0.0, 255.0)).astype(np.uint8)
  rgba[:, :, 3] = alpha_u8

  # Optional trim check & premultiplied target resize
  if args.width > 0 and args.height > 0:
    rgba = _resize_premultiplied_rgba(rgba, args.width, args.height)
    # Re-apply exact bleed color on fully transparent pixels after resize
    z2 = rgba[:, :, 3] == 0
    rgba[z2, 0] = br
    rgba[z2, 1] = bg
    rgba[z2, 2] = bb

  _write_rgba_webp(rgba, out, args.quality)
  size_kb = out.stat().st_size / 1024.0
  trans_pct = 100.0 * float(np.count_nonzero(rgba[:, :, 3] == 0)) / (rgba.shape[0] * rgba.shape[1])
  print(
      f"Matted RGBA ({key}) -> {out} "
      f"({rgba.shape[1]}x{rgba.shape[0]}, {size_kb:.1f} KB, transparent={trans_pct:.1f}%)"
  )


def _span_str(arr: np.ndarray, denom: int, thresh: float) -> str | None:
  ratios = arr.astype(np.float64) / float(max(1, denom))
  idx = np.flatnonzero(ratios > thresh)
  if idx.size == 0:
    return None
  return f"{(100.0 * idx[0] / len(arr)):.2f}% .. {(100.0 * idx[-1] / len(arr)):.2f}%"


def cmd_inspect_alpha(args: argparse.Namespace) -> None:
  src = Path(args.src)
  with Image.open(src) as im:
    rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
  h, w = rgba.shape[:2]
  alpha = rgba[:, :, 3]
  size_kb = src.stat().st_size / 1024.0
  trans_pct = 100.0 * float(np.count_nonzero(alpha == 0)) / (w * h)

  col_solid = np.sum(alpha > 240, axis=0)
  row_solid = np.sum(alpha > 240, axis=1)
  col_vis = np.sum(alpha > 20, axis=0)
  row_vis = np.sum(alpha > 20, axis=1)

  b_l = int(np.count_nonzero(alpha[:, :4] > 200))
  b_r = int(np.count_nonzero(alpha[:, -4:] > 200))
  b_t = int(np.count_nonzero(alpha[:4, :] > 200))
  b_b = int(np.count_nonzero(alpha[-4:, :] > 200))

  anchored = []
  if b_l / (h * 4) > 0.06:
    anchored.append("left")
  if b_r / (h * 4) > 0.06:
    anchored.append("right")
  if b_t / (w * 4) > 0.06:
    anchored.append("top")
  if b_b / (w * 4) > 0.06:
    anchored.append("bottom")

  print(f"{src.name}: {w}x{h} ({size_kb:.1f} KB), transparent={trans_pct:.1f}%")
  print(f"  anchored outer borders: {', '.join(anchored) if anchored else 'NONE (centered floating object)'}")
  for label, val in [
      ("visible X span (>5%): ", _span_str(col_vis, h, 0.05)),
      ("visible Y span (>5%): ", _span_str(row_vis, w, 0.05)),
      ("solid X band (>85%):  ", _span_str(col_solid, h, 0.85)),
      ("solid Y band (>85%):  ", _span_str(row_solid, w, 0.85)),
  ]:
    if val:
      print(f"  {label}{val}")


def _fit_backdrop_surface(rgb_f: np.ndarray, margin_px: int) -> np.ndarray:
  h, w = rgb_f.shape[:2]
  ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
  xn = (xs / max(1, w - 1)) * 2.0 - 1.0
  yn = (ys / max(1, h - 1)) * 2.0 - 1.0
  border = np.zeros((h, w), dtype=bool)
  border[:margin_px, :] = True
  border[-margin_px:, :] = True
  border[:, :margin_px] = True
  border[:, -margin_px:] = True
  # Keep only outer frame points with low local gradient so table-edge shading fits smoothly
  gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
  gx = ndimage.sobel(gray, axis=1)
  gy = ndimage.sobel(gray, axis=0)
  grad = np.hypot(gx, gy)
  sample_mask = border & (grad < np.percentile(grad[border], 75))
  if np.count_nonzero(sample_mask) < 64:
    sample_mask = border
  sx = xn[sample_mask]
  sy = yn[sample_mask]
  design = np.column_stack([np.ones_like(sx), sx, sy, sx * sx, sy * sy, sx * sy])
  full_basis = np.stack(
      [np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], axis=2
  )
  surface = np.empty_like(rgb_f)
  for ch in range(3):
    coef, *_ = np.linalg.lstsq(design, rgb_f[sample_mask, ch], rcond=None)
    surface[:, :, ch] = np.sum(full_basis * coef[None, None, :], axis=2)
  return np.clip(surface, 0.0, 1.0)


def cmd_backdrop(args: argparse.Namespace) -> None:
  """Isolate a centered studio product photo shot on a smooth uniform sweep
  using quadratic backdrop estimation, Sobel gradient barrier, border-seeded
  flood fill, hole filling, neutral white-balance shift, and feathered alpha.
  """
  src = Path(args.src)
  out = Path(args.out)
  br, bg, bb = args.bleed

  with Image.open(src) as im:
    rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
  h, w = rgb_u8.shape[:2]
  rgb_f = rgb_u8.astype(np.float32) / 255.0

  # Optional subtle warm-cast neutralization so studio hardware integrates cleanly on Snow/Dark
  if args.neutralize > 0.0:
    ref = _fit_backdrop_surface(rgb_f, margin_px=max(8, min(h, w) // 24))
    mean_bg = np.mean(ref, axis=(0, 1))
    target_lum = float(np.mean(mean_bg))
    gain = target_lum / np.maximum(mean_bg, 0.05)
    # Blend toward neutral white balance with strength `neutralize`
    blend_gain = 1.0 + args.neutralize * (gain - 1.0)
    rgb_f = np.clip(rgb_f * blend_gain[None, None, :], 0.0, 1.0)

  surface = _fit_backdrop_surface(rgb_f, margin_px=max(8, min(h, w) // 24))
  diff = np.linalg.norm(rgb_f - surface, axis=2)

  gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
  gx = ndimage.sobel(gray, axis=1)
  gy = ndimage.sobel(gray, axis=0)
  grad = ndimage.gaussian_filter(np.hypot(gx, gy), sigma=1.1)

  # Backdrop score combines color distance from quadratic sweep + edge barrier
  bg_candidate = (diff < args.dist_thresh) & (grad < args.edge_thresh)
  # Ensure extreme 2px outer border seeds connect cleanly
  bg_candidate[:2, :] = True
  bg_candidate[-2:, :] = True
  bg_candidate[:, :2] = True
  bg_candidate[:, -2:] = True

  # Keep ONLY pixels reachable from outer frame border
  labeled, _ = ndimage.label(bg_candidate)
  border_labels = np.unique(
      np.concatenate([
          labeled[0, :],
          labeled[-1, :],
          labeled[:, 0],
          labeled[:, -1],
      ])
  )
  border_labels = border_labels[border_labels > 0]
  bg_flood = np.isin(labeled, border_labels)

  # Foreground is inverse of border flood-fill; close small perimeter pinholes and fill interior holes
  fg_bin = ~bg_flood
  if args.close_radius > 0:
    fg_bin = ndimage.binary_closing(fg_bin, iterations=args.close_radius)
  fg_bin = ndimage.binary_fill_holes(fg_bin)

  # Discard tiny detached noise islands
  fg_lbl, n_fg = ndimage.label(fg_bin)
  if n_fg > 0 and args.min_island > 0:
    counts = np.bincount(fg_lbl.ravel())
    keep = counts >= args.min_island
    keep[0] = False
    fg_bin = keep[fg_lbl]

  # Erode slightly then smooth feather alpha for clean anti-aliased cutout with zero table rim
  if args.erode_px > 0:
    fg_bin = ndimage.binary_erosion(fg_bin, iterations=args.erode_px)

  alpha_f = fg_bin.astype(np.float32)
  if args.feather > 0.0:
    # Signed distance blur biased slightly inward so sweep edge pixels fade smoothly
    dist_in = ndimage.distance_transform_edt(fg_bin)
    alpha_f = np.clip(dist_in / max(1.0, args.feather), 0.0, 1.0)
    alpha_f = ndimage.gaussian_filter(alpha_f, sigma=0.75)
  alpha_u8 = np.round(np.clip(alpha_f, 0.0, 1.0) * 255.0).astype(np.uint8)

  # Decontaminate semitransparent outer perimeter toward nearest interior pixel
  work_rgb = np.round(rgb_f * 255.0).astype(np.float32)
  solid_mask = alpha_u8 >= 235
  if np.any(solid_mask):
    _, nearest_idx = ndimage.distance_transform_edt(~solid_mask, return_indices=True)
    nearest_rgb = work_rgb[nearest_idx[0], nearest_idx[1]]
    rim = (alpha_u8 > 0) & (alpha_u8 < 235)
    mix = np.clip((235.0 - alpha_u8.astype(np.float32)) / 235.0, 0.0, 0.90)[:, :, None]
    work_rgb = np.where(rim[:, :, None], work_rgb * (1.0 - mix) + nearest_rgb * mix, work_rgb)

  zero = alpha_u8 == 0
  work_rgb[zero, 0] = br
  work_rgb[zero, 1] = bg
  work_rgb[zero, 2] = bb

  rgba = np.empty((h, w, 4), dtype=np.uint8)
  rgba[:, :, :3] = np.round(np.clip(work_rgb, 0.0, 255.0)).astype(np.uint8)
  rgba[:, :, 3] = alpha_u8

  # Auto-crop to subject bounding box + symmetric padding before square/target resize
  vis_y, vis_x = np.nonzero(rgba[:, :, 3] > 10)
  if vis_y.size > 0 and args.trim_pad >= 0:
    y0, y1 = int(vis_y.min()), int(vis_y.max()) + 1
    x0, x1 = int(vis_x.min()), int(vis_x.max()) + 1
    box_w, box_h = x1 - x0, y1 - y0
    side = max(box_w, box_h)
    pad = int(round(side * args.trim_pad))
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    half = side // 2 + pad
    sq = np.zeros((half * 2, half * 2, 4), dtype=np.uint8)
    sq[:, :, 0] = br
    sq[:, :, 1] = bg
    sq[:, :, 2] = bb
    sx0 = max(0, cx - half)
    sy0 = max(0, cy - half)
    sx1 = min(w, cx + half)
    sy1 = min(h, cy + half)
    dx0 = sx0 - (cx - half)
    dy0 = sy0 - (cy - half)
    sq[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = rgba[sy0:sy1, sx0:sx1]
    rgba = sq

  if args.width > 0 and args.height > 0:
    rgba = _resize_premultiplied_rgba(rgba, args.width, args.height)
    z2 = rgba[:, :, 3] == 0
    rgba[z2, 0] = br
    rgba[z2, 1] = bg
    rgba[z2, 2] = bb

  _write_rgba_webp(rgba, out, args.quality)

  if args.preview_dir:
    pdir = Path(args.preview_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    af = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg_rgb = rgba[:, :, :3].astype(np.float32)
    comps = []
    for bg_hex in [(243, 247, 251), (22, 33, 48)]:  # Snow Light & Snow Dark
      bg_arr = np.array(bg_hex, dtype=np.float32)[None, None, :]
      comp = np.round(fg_rgb * af + bg_arr * (1.0 - af)).astype(np.uint8)
      comps.append(comp)
    side_by_side = np.concatenate(comps, axis=1)
    Image.fromarray(side_by_side, mode="RGB").save(pdir / f"{out.stem}_preview.png")

  size_kb = out.stat().st_size / 1024.0
  trans_pct = 100.0 * float(np.count_nonzero(rgba[:, :, 3] == 0)) / (rgba.shape[0] * rgba.shape[1])
  print(f"Matted backdrop -> {out} ({rgba.shape[1]}x{rgba.shape[0]}, {size_kb:.1f} KB, transparent={trans_pct:.1f}%)")


def main() -> int:
  parser = argparse.ArgumentParser(description="Matte and inspect YT Clean PWA visual layers.")
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_base = sub.add_parser("export-base", help="Resize opaque scene render to WebP.")
  p_base.add_argument("--src", required=True)
  p_base.add_argument("--out", required=True)
  p_base.add_argument("--width", type=int, default=1600)
  p_base.add_argument("--height", type=int, default=900)
  p_base.add_argument("--quality", type=int, default=84)
  p_base.set_defaults(func=cmd_export_base)

  p_ch = sub.add_parser("chroma", help="Matte solid green/magenta chroma studio photo to RGBA WebP.")
  p_ch.add_argument("--src", required=True)
  p_ch.add_argument("--out", required=True)
  p_ch.add_argument("--key", choices=["green", "magenta"], required=True)
  p_ch.add_argument("--width", type=int, default=1440)
  p_ch.add_argument("--height", type=int, default=810)
  p_ch.add_argument("--bleed", type=_parse_bleed, default=(24, 24, 26))
  p_ch.add_argument("--quality", type=int, default=86)
  p_ch.add_argument("--min-island", type=int, default=120)
  p_ch.add_argument("--soft-lo", type=float, default=0.14)
  p_ch.add_argument("--soft-hi", type=float, default=0.34)
  p_ch.set_defaults(func=cmd_chroma)

  p_bd = sub.add_parser("backdrop", help="Isolate studio object on uniform sweep using gradient-barrier flood fill.")
  p_bd.add_argument("--src", required=True)
  p_bd.add_argument("--out", required=True)
  p_bd.add_argument("--width", type=int, default=512)
  p_bd.add_argument("--height", type=int, default=512)
  p_bd.add_argument("--bleed", type=_parse_bleed, default=(120, 128, 136))
  p_bd.add_argument("--quality", type=int, default=88)
  p_bd.add_argument("--dist-thresh", type=float, default=0.075)
  p_bd.add_argument("--edge-thresh", type=float, default=0.14)
  p_bd.add_argument("--close-radius", type=int, default=3)
  p_bd.add_argument("--erode-px", type=int, default=2)
  p_bd.add_argument("--feather", type=float, default=2.2)
  p_bd.add_argument("--min-island", type=int, default=400)
  p_bd.add_argument("--neutralize", type=float, default=0.65)
  p_bd.add_argument("--trim-pad", type=float, default=0.08)
  p_bd.add_argument("--preview-dir", default="")
  p_bd.set_defaults(func=cmd_backdrop)

  p_in = sub.add_parser("inspect-alpha", help="Inspect alpha bounds and anchored borders.")
  p_in.add_argument("--src", required=True)
  p_in.set_defaults(func=cmd_inspect_alpha)

  args = parser.parse_args()
  args.func(args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
