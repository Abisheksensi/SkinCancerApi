# utils.py
from PIL import Image
import io
import base64
import numpy as np
import torch
import cv2

def overlay_mask_on_image(pil_image: Image.Image, mask_image: Image.Image, color=(255,0,0), alpha=0.45) -> Image.Image:
    base = pil_image.convert("RGBA")
    mask = mask_image.convert("L")
    mask_arr = np.array(mask).astype(np.uint8)
    alpha_channel = (mask_arr > 128).astype(np.uint8) * int(alpha * 255)
    mask_rgba = Image.new("RGBA", base.size, color + (0,))
    mask_rgba.putalpha(Image.fromarray(alpha_channel, mode="L"))
    out = Image.alpha_composite(base, mask_rgba)
    return out

def pil_to_base64_png(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def dummy_mask_generator(pil_image: Image.Image) -> Image.Image:
    arr = np.array(pil_image.convert("L"))
    th = int(arr.mean())
    mask = ((arr > th) * 255).astype("uint8")
    return Image.fromarray(mask, mode="L")

def postprocess_model_mask(output_tensor: torch.Tensor, metadata: dict, threshold: float = 0.5) -> Image.Image:
    with torch.no_grad():
        if isinstance(output_tensor, (list, tuple)):
            output_tensor = output_tensor[0]
        out = output_tensor.cpu()
        if out.dim() == 4:
            out = out[0]
        if out.dim() == 3 and out.shape[0] > 1:
            out = out[0]
        out = torch.sigmoid(out)
        mask = (out.numpy() > threshold).astype("uint8") * 255
        if mask.ndim == 3:
            mask = mask[0]
        mask_h, mask_w = mask.shape[:2]
        crop_w, crop_h = metadata.get("cropped_size", (mask_w, mask_h))
        if (mask_w, mask_h) != (crop_w, crop_h):
            import cv2
            mask = cv2.resize(mask, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
        orig_w, orig_h = metadata.get("orig_size", (crop_w, crop_h))
        full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        x1, y1, x2, y2 = metadata.get("bbox", (0,0,orig_w,orig_h))
        full_mask[y1:y2, x1:x2] = mask
        return Image.fromarray(full_mask, mode="L")
