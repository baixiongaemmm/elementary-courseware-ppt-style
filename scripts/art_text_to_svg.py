import sys
import cv2
import numpy as np

def mask_to_svg_path(mask, eps_ratio=0.0009, min_area=10):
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

def convert_art_text_to_svg(img_path, out_svg_path, c1="#FFF7DC", c2="#F2CE88", c3="#C4833A", light_bg=False):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if light_bg:
        gray = 255 - gray

    fg = (gray > 32).astype(np.uint8) * 255
    coords = cv2.findNonZero(fg)
    if coords is None:
        raise ValueError("No foreground found")
    x, y, w, h = cv2.boundingRect(coords)
    pad = 12
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)

    crop_gray = gray[y0:y1, x0:x1]
    smooth = cv2.GaussianBlur(crop_gray, (3, 3), 0)
    cw, ch = crop_gray.shape[1], crop_gray.shape[0]

    # Single merged vector layer preserving crisp flying-white brush details
    mask = (smooth > 42).astype(np.uint8) * 255
    d_single = mask_to_svg_path(mask, eps_ratio=0.00085, min_area=10)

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
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"OK: Single-layer vector SVG saved -> {out_svg_path} ({cw}x{ch}, size={len(svg)} bytes)")

if __name__ == "__main__":
    convert_art_text_to_svg(sys.argv[1], sys.argv[2])
