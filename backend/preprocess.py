# preprocess.py
from typing import Tuple, Dict, Any
from PIL import Image
import numpy as np
import cv2
import torch
import torchvision.transforms as T

DEFAULT_INPUT_SIZE = (256, 256)
DEFAULT_HAIR_KERNEL = 17
DEFAULT_BLACKHAT_TH = 10
DEFAULT_DILATE_ITER = 1
DEFAULT_CLAHE_CLIP = 2.0
DEFAULT_CLAHE_GRID = (8, 8)
DEFAULT_VIGNETTE_BLUR = 151
DEFAULT_VIGNETTE_STRENGTH = 0.85

def hair_removal_cv(img_rgb: np.ndarray,
                    kernel_size: int = DEFAULT_HAIR_KERNEL,
                    blackhat_threshold: int = DEFAULT_BLACKHAT_TH,
                    dilate_iter: int = DEFAULT_DILATE_ITER,
                    inpaint_method = cv2.INPAINT_TELEA) -> np.ndarray:
    if img_rgb.dtype != np.uint8:
        img = (img_rgb * 255).astype(np.uint8)
    else:
        img = img_rgb.copy()
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = max(3, kernel_size // 2 * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, blackhat_threshold, 255, cv2.THRESH_BINARY)
    if dilate_iter > 0:
        hair_mask = cv2.dilate(hair_mask, np.ones((3, 3), np.uint8), iterations=dilate_iter)
    hair_mask = cv2.medianBlur(hair_mask, 3)
    try:
        inpainted = cv2.inpaint(img_bgr, hair_mask, inpaintRadius=2, flags=inpaint_method)
    except Exception:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cleaned_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    return cleaned_rgb

def remove_vignette_gaussian(img_rgb: np.ndarray,
                             blur_kernel: int = DEFAULT_VIGNETTE_BLUR,
                             strength: float = DEFAULT_VIGNETTE_STRENGTH) -> np.ndarray:
    if img_rgb.dtype != np.uint8:
        img = (img_rgb * 255).astype(np.uint8)
    else:
        img = img_rgb.copy()
    h, w = img.shape[:2]
    max_k = max(1, min(h, w) // 2 * 2 - 1)
    bk = min(blur_kernel, max_k) if max_k >= 3 else 3
    if bk % 2 == 0:
        bk = bk - 1 if bk > 3 else 3
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    bg = cv2.GaussianBlur(L, (bk, bk), 0)
    corrected_L = cv2.addWeighted(L.astype(np.float32), 1.0, bg.astype(np.float32), -float(strength), 128.0)
    corrected_L = np.clip(corrected_L, 0, 255).astype("uint8")
    lab_corrected = cv2.merge((corrected_L, A, B))
    rgb_corrected = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2RGB)
    return rgb_corrected

def apply_clahe_rgb(img_rgb: np.ndarray,
                    clip_limit: float = DEFAULT_CLAHE_CLIP,
                    tile_grid_size: Tuple[int, int] = DEFAULT_CLAHE_GRID) -> np.ndarray:
    if img_rgb.dtype != np.uint8:
        img = (img_rgb * 255).astype(np.uint8)
    else:
        img = img_rgb.copy()
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
    return rgb2

def preprocess_for_model(pil_image: Image.Image,
                         size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
                         do_hair_removal: bool = True,
                         do_vignette_mask: bool = True,
                         do_clahe: bool = True,
                         kernel_size: int = DEFAULT_HAIR_KERNEL,
                         blackhat_threshold: int = DEFAULT_BLACKHAT_TH,
                         dilate_iter: int = DEFAULT_DILATE_ITER,
                         vignette_blur: int = DEFAULT_VIGNETTE_BLUR,
                         vignette_strength: float = DEFAULT_VIGNETTE_STRENGTH,
                         clahe_clip: float = DEFAULT_CLAHE_CLIP,
                         clahe_grid: Tuple[int, int] = DEFAULT_CLAHE_GRID,
                         normalize: bool = False):
    img = pil_image.convert("RGB")
    img_np = np.array(img)
    intermediates = {"original": img.copy()}
    if do_hair_removal:
        try:
            img_np = hair_removal_cv(img_np, kernel_size=kernel_size, blackhat_threshold=blackhat_threshold, dilate_iter=dilate_iter)
            intermediates["hair_removed"] = Image.fromarray(img_np)
        except Exception:
            intermediates["hair_removed"] = Image.fromarray(img_np)
    if do_vignette_mask:
        try:
            img_np = remove_vignette_gaussian(img_np, blur_kernel=vignette_blur, strength=vignette_strength)
            intermediates["vignette_removed"] = Image.fromarray(img_np)
        except Exception:
            intermediates["vignette_removed"] = Image.fromarray(img_np)
    if do_clahe:
        try:
            img_np = apply_clahe_rgb(img_np, clip_limit=clahe_clip, tile_grid_size=clahe_grid)
            intermediates["clahe_full"] = Image.fromarray(img_np)
        except Exception:
            intermediates["clahe_full"] = Image.fromarray(img_np)

    pil_processed = Image.fromarray(img_np)
    transforms = [T.Resize(size), T.ToTensor()]
    if normalize:
        transforms.append(T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]))
    transform = T.Compose(transforms)
    tensor = transform(pil_processed).unsqueeze(0)
    meta = {
        "orig_size": pil_image.size,
        "cropped_size": pil_processed.size,
        "bbox": (0, 0, pil_image.size[0], pil_image.size[1]),
        "pil_intermediates": intermediates
    }
    return tensor, meta

def preprocess_pil_steps(pil_image: Image.Image,
                         do_hair_removal: bool = True,
                         do_vignette_mask: bool = True,
                         do_clahe: bool = True) -> dict:
    img = pil_image.convert("RGB")
    img_np = np.array(img)
    out = {"original": img.copy()}
    try:
        hr = hair_removal_cv(img_np.copy())
        out["hair_removed"] = Image.fromarray(hr)
        img_np = hr
    except Exception:
        out["hair_removed"] = Image.fromarray(img_np)
    try:
        vg = remove_vignette_gaussian(img_np.copy())
        out["vignette_removed"] = Image.fromarray(vg)
        img_np = vg
    except Exception:
        out["vignette_removed"] = Image.fromarray(img_np)
    try:
        cl = apply_clahe_rgb(img_np.copy())
        out["clahe_cropped"] = Image.fromarray(cl)
        img_np = cl
    except Exception:
        out["clahe_cropped"] = Image.fromarray(img_np)
    out["mask_full"] = Image.fromarray((np.ones((img_np.shape[0], img_np.shape[1]))*255).astype("uint8"))
    out["final_preview"] = Image.fromarray(img_np).resize(DEFAULT_INPUT_SIZE)
    out["cropped"] = out["final_preview"]
    return out
