import argparse
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def mask_to_svg_path(mask, eps_ratio=0.00085, min_area=10):
    # RETR_CCOMP + fill-rule="evenodd" keeps all inner holes (口/日/目) intact in ONE single merged <path>
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ""
    parts = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        eps = max(0.75, eps_ratio * peri)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts = approx.reshape(-1, 2)
        d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for x, y in pts[1:]:
            d.append(f"L {x:.1f} {y:.1f}")
        d.append("Z")
        parts.append(" ".join(d))
    return " ".join(parts)


def render_font_to_mask(text, font_path, font_size=240):
    """Fallback when AI image generation is unavailable: render calligraphy/display font with organic size & vertical rhythm."""
    W, H = max(1600, len(text) * 320), 460
    img = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(img)
    n = len(text)
    # Organic rhythm: endpoints slightly larger, subtle vertical stagger
    scales = [1.08 if i in (0, n - 1) else (0.94 if i % 2 == 1 else 1.02) for i in range(n)]
    y_offs = [-8 if i % 2 == 0 else 8 for i in range(n)]
    items = []
    for ch, sc in zip(text, scales):
        f = ImageFont.truetype(font_path, int(font_size * sc))
        bbox = draw.textbbox((0, 0), ch, font=f)
        items.append((ch, f, bbox, bbox[2] - bbox[0], bbox[3] - bbox[1]))
    gap = int(font_size * 0.14)
    total_w = sum(x[3] for x in items) + gap * max(0, n - 1)
    cur_x = (W - total_w) // 2
    base_y = H // 2
    for (ch, f, bbox, cw, ch_h), yo in zip(items, y_offs):
        draw.text((cur_x - bbox[0], base_y - ch_h // 2 - bbox[1] + yo), ch, fill=0, font=f)
        cur_x += cw + gap
    return 255 - np.array(img)


def save_single_layer_svg(gray_fg, out_svg_path, colors=("#FFF7DC", "#F2CE88", "#C4833A"), thresh=42):
    fg = (gray_fg > 32).astype(np.uint8) * 255
    coords = cv2.findNonZero(fg)
    if coords is None:
        raise ValueError("No foreground found in image")
    x, y, w, h = cv2.boundingRect(coords)
    pad = 12
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(gray_fg.shape[1], x + w + pad), min(gray_fg.shape[0], y + h + pad)

    crop_gray = gray_fg[y0:y1, x0:x1]
    smooth = cv2.GaussianBlur(crop_gray, (3, 3), 0)
    cw, ch = crop_gray.shape[1], crop_gray.shape[0]

    mask = (smooth > thresh).astype(np.uint8) * 255
    d_single = mask_to_svg_path(mask, eps_ratio=0.00085, min_area=10)
    c1, c2, c3 = colors

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cw} {ch}" width="{cw}" height="{ch}">
  <defs>
    <linearGradient id="artTextGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{c1}"/>
      <stop offset="48%" stop-color="{c2}"/>
      <stop offset="100%" stop-color="{c3}"/>
    </linearGradient>
  </defs>
  <!-- 单层合并全矢量艺术字路径（整体可选、无损缩放、一键改色） -->
  <path d="{d_single}" fill="url(#artTextGrad)" fill-rule="evenodd"/>
</svg>
'''
    os.makedirs(os.path.dirname(os.path.abspath(out_svg_path)), exist_ok=True)
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"OK: Single-layer vector SVG saved -> {out_svg_path} ({cw}x{ch}, size={len(svg)} bytes)")


def convert_art_text_to_svg(img_path, out_svg_path, c1="#FFF7DC", c2="#F2CE88", c3="#C4833A", light_bg=False):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if light_bg:
        gray = 255 - gray
    save_single_layer_svg(gray, out_svg_path, colors=(c1, c2, c3))


def main():
    ap = argparse.ArgumentParser(description="Convert AI art-text image (or calligraphy font fallback) to single-layer vector SVG.")
    ap.add_argument("input_img", nargs="?", help="Input AI-generated art-text image (pure black or pure white background)")
    ap.add_argument("output_svg", nargs="?", help="Output single-layer SVG path")
    ap.add_argument("--out", dest="out_opt", help="Output SVG path (alternative to positional)")
    ap.add_argument("--light-bg", action="store_true", help="Set when input image has pure white background (#FFFFFF) and dark ink")
    ap.add_argument("--colors", default="#FFF7DC,#F2CE88,#C4833A", help="3-stop vertical gradient HEX colors, comma-separated")
    ap.add_argument("--text", help="Fallback mode: text to render with a calligraphy/display TTF font")
    ap.add_argument("--font", help="Fallback mode: path to calligraphy/display .ttf/.otf font")
    args = ap.parse_args()

    out_path = args.out_opt or args.output_svg
    if not out_path:
        ap.error("Please specify output SVG path.")
    cols = [c.strip() for c in args.colors.split(",")]
    if len(cols) != 3:
        ap.error("--colors must have exactly 3 comma-separated HEX colors.")

    if args.text and args.font:
        gray_fg = render_font_to_mask(args.text, args.font)
        save_single_layer_svg(gray_fg, out_path, colors=tuple(cols), thresh=50)
    elif args.input_img:
        convert_art_text_to_svg(args.input_img, out_path, cols[0], cols[1], cols[2], light_bg=args.light_bg)
    else:
        ap.error("Provide either <input_img> <output_svg> OR --text <str> --font <ttf> --out <svg>.")


if __name__ == "__main__":
    main()
