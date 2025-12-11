# report_generator.py
from io import BytesIO
from typing import Optional, Tuple, Dict, Any
import math
from PIL import Image
import numpy as np
import cv2
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
from reportlab.lib.units import mm

def mask_to_binary_numpy(pil_mask: Image.Image) -> np.ndarray:
    m = pil_mask.convert("L")
    arr = np.array(m)
    bin_mask = (arr > 127).astype("uint8")
    return bin_mask

def compute_area_pixels(bin_mask: np.ndarray) -> int:
    return int(bin_mask.sum())

def compute_equivalent_diameter_pixels(area_px: int) -> float:
    if area_px <= 0:
        return 0.0
    return 2.0 * math.sqrt(float(area_px) / math.pi)

def compute_diameter(mm_per_pixel: Optional[float], diameter_px: float) -> Tuple[float, Optional[float]]:
    if mm_per_pixel is None:
        return diameter_px, None
    return diameter_px, diameter_px * mm_per_pixel

def compute_asymmetry(bin_mask: np.ndarray) -> float:
    if bin_mask.sum() == 0:
        return 0.0
    rotated = np.rot90(bin_mask, 2)
    if rotated.shape != bin_mask.shape:
        minh = min(rotated.shape[0], bin_mask.shape[0])
        minw = min(rotated.shape[1], bin_mask.shape[1])
        rotated = rotated[:minh, :minw]
        orig = bin_mask[:minh, :minw]
    else:
        orig = bin_mask
    inter = np.logical_and(orig, rotated).sum()
    union = np.logical_or(orig, rotated).sum()
    if union == 0:
        return 0.0
    iou = inter / union
    asym = float(max(0.0, 1.0 - iou))
    return asym

def compute_border_irregularity(bin_mask: np.ndarray) -> float:
    area = compute_area_pixels(bin_mask)
    if area == 0:
        return 0.0
    mask255 = (bin_mask * 255).astype("uint8")
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    if perim <= 0:
        return 0.0
    circularity = (4.0 * math.pi * area) / (perim * perim)
    circularity = max(0.0, min(1.0, circularity))
    irregularity = 1.0 - circularity
    return float(irregularity)

def compute_color_features(pil_image: Image.Image, bin_mask: np.ndarray, max_clusters: int = 6):
    img = pil_image.convert("RGB")
    arr = np.array(img)
    mask_flat = bin_mask.flatten().astype(bool)
    pixels = arr.reshape(-1, 3)[mask_flat]
    if pixels.shape[0] == 0:
        return {"n_colors": 0, "color_variance": 0.0, "dominant_colors": []}
    if pixels.shape[0] < 8:
        var = float(np.var(pixels, axis=0).mean())
        unique = np.unique(pixels.reshape(-1,3), axis=0)
        dom = [tuple(map(int,c)) for c in unique[:max_clusters].tolist()]
        return {"n_colors": int(len(unique)), "color_variance": float(var), "dominant_colors": dom}
    pixels_f = pixels.astype("float32")
    best_k = 1
    prev_compactness = None
    for k in range(1, min(max_clusters, len(pixels)) + 1):
        compactness, labels, centers = cv2.kmeans(pixels_f, k, None,
                                                  (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0),
                                                  3, cv2.KMEANS_PP_CENTERS)
        if prev_compactness is not None:
            drop = (prev_compactness - compactness) / (prev_compactness + 1e-9)
            if drop < 0.15:
                best_k = k - 1
                break
        prev_compactness = compactness
    else:
        best_k = min(max_clusters, len(pixels))
    k = max(1, best_k)
    _, labels, centers = cv2.kmeans(pixels_f, k, None,
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0),
                                   5, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(int)
    dominant = [tuple(map(int, c)) for c in centers.tolist()]
    color_var = float(np.var(pixels, axis=0).mean())
    return {"n_colors": int(k), "color_variance": float(color_var), "dominant_colors": dominant}

def interpret_abcd_scores(A: float, B: float, C_info: Dict[str,Any], D_px: float, D_mm: Optional[float]):
    if A < 0.2:
        a_text = "Low asymmetry (likely symmetric)"
    elif A < 0.5:
        a_text = "Moderate asymmetry — consider closer review"
    else:
        a_text = "High asymmetry — suspicious"
    if B < 0.2:
        b_text = "Smooth border (low irregularity)"
    elif B < 0.5:
        b_text = "Moderate border irregularity"
    else:
        b_text = "Marked border irregularity — suspicious"
    ncol = C_info.get("n_colors", 0)
    if ncol <= 1:
        c_text = "Uniform color"
    elif ncol <= 3:
        c_text = f"{ncol} dominant colors — moderate color variation"
    else:
        c_text = f"{ncol} dominant colors — high color variation (suspicious)"
    diam_text = f"{D_px:.1f} px"
    if D_mm is not None:
        diam_text += f" (~{D_mm:.1f} mm)"
    if D_mm is None:
        d_text = "Diameter in pixels shown. Provide pixel/mm scale for mm estimate."
    else:
        if D_mm < 6:
            d_text = "Small diameter (unlikely malignant by size alone)"
        elif D_mm < 10:
            d_text = "Intermediate diameter — consider follow-up"
        else:
            d_text = "Large diameter — suspicious"
    return {"A_text": a_text, "B_text": b_text, "C_text": c_text, "D_text": d_text, "diam_text": diam_text}

def generate_abcd_pdf_bytes(pil_image: Image.Image,
                            pil_mask: Image.Image,
                            classification: Optional[Dict[str,Any]] = None,
                            pixels_per_mm: Optional[float] = None,
                            title: str = "ABCD Report") -> bytes:
    pil_img = pil_image.convert("RGB")
    pil_mask = pil_mask.convert("L").resize(pil_img.size, resample=Image.NEAREST)
    bin_mask = mask_to_binary_numpy(pil_mask)
    area_px = compute_area_pixels(bin_mask)
    diameter_px = compute_equivalent_diameter_pixels(area_px)
    mm_per_pixel = None
    if pixels_per_mm is not None and pixels_per_mm > 0:
        mm_per_pixel = 1.0 / float(pixels_per_mm)
    diameter_px_val, diameter_mm = compute_diameter(mm_per_pixel, diameter_px)
    A = compute_asymmetry(bin_mask)
    B = compute_border_irregularity(bin_mask)
    C_info = compute_color_features(pil_img, bin_mask, max_clusters=6)
    interpretation = interpret_abcd_scores(A, B, C_info, diameter_px_val, diameter_mm)
    overlay = Image.new("RGBA", pil_img.size)
    base_rgba = pil_img.convert("RGBA")
    mask_arr = np.array(pil_mask)
    alpha = (mask_arr > 127).astype("uint8") * 140
    red = Image.new("RGBA", pil_img.size, (255,0,0,0))
    red.putalpha(Image.fromarray(alpha, mode="L"))
    overlay_img = Image.alpha_composite(base_rgba, red)
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, height - 50, title)
    max_w = 180 * mm
    max_h = 120 * mm
    ratio = min(max_w / overlay_img.width, max_h / overlay_img.height, 1.0)
    thumb_w = int(overlay_img.width * ratio)
    thumb_h = int(overlay_img.height * ratio)
    overlay_thumb = overlay_img.resize((thumb_w, thumb_h))
    c.drawImage(ImageReader(overlay_thumb), 40, height - 70 - thumb_h, width=thumb_w, height=thumb_h)
    x0 = 40 + thumb_w + 20
    y0 = height - 70
    c.setFont("Helvetica", 12)
    c.drawString(x0, y0, f"Area (px): {area_px}")
    c.drawString(x0, y0 - 18, f"Equivalent diameter (px): {diameter_px_val:.1f}")
    if diameter_mm is not None:
        c.drawString(x0, y0 - 36, f"Equivalent diameter (mm): {diameter_mm:.1f}")
    else:
        c.drawString(x0, y0 - 36, f"Equivalent diameter (mm): N/A (no scale)")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(x0, y0 - 70, "ABCD Scores")
    c.setFont("Helvetica", 12)
    c.drawString(x0, y0 - 90, f"A (Asymmetry): {A:.3f}")
    c.drawString(x0, y0 - 108, f"B (Border irregularity): {B:.3f}")
    c.drawString(x0, y0 - 126, f"C (Color clusters): {C_info.get('n_colors',0)}")
    c.drawString(x0, y0 - 144, f"D (Diameter px): {diameter_px_val:.1f}")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(40, y0 - thumb_h - 40, "Interpretation")
    c.setFont("Helvetica", 11)
    text_y = y0 - thumb_h - 60
    wrap_spacing = 14
    c.drawString(40, text_y, f"A: {interpretation['A_text']}")
    c.drawString(40, text_y - wrap_spacing, f"B: {interpretation['B_text']}")
    c.drawString(40, text_y - 2*wrap_spacing, f"C: {interpretation['C_text']}")
    c.drawString(40, text_y - 3*wrap_spacing, f"D: {interpretation['D_text']}")
    dom = C_info.get("dominant_colors", [])
    dom_str = ", ".join([f"rgb{tuple(c)}" for c in dom[:4]])
    c.drawString(40, text_y - 5*wrap_spacing, f"Dominant colors: {dom_str if dom_str else 'N/A'}")
    if classification is not None:
        lab = classification.get("label", "N/A")
        prob = classification.get("prob", None)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(x0, y0 - 200, "Classifier result")
        c.setFont("Helvetica", 11)
        if prob is not None:
            c.drawString(x0, y0 - 220, f"Label: {lab} (probability: {prob:.2f})")
        else:
            c.drawString(x0, y0 - 220, f"Label: {lab}")
    c.setFont("Helvetica-Oblique", 8)
    c.setFillColor(colors.grey)
    footer_y = 40
    c.drawString(40, footer_y + 10, "This report provides automated image analysis metrics (ABCD heuristic).")
    c.drawString(40, footer_y, "Not a clinical diagnosis. Consult a dermatologist for medical decisions.")
    c.showPage()
    c.save()
    pdf_bytes = buf.getvalue()
    buf.close()
    return pdf_bytes
