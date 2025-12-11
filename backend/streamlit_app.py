# streamlit_app.py
import io
import time
from pathlib import Path
from typing import Optional, Dict, Any

import streamlit as st
from PIL import Image
import torch
import numpy as np

from preprocess import preprocess_for_model, preprocess_pil_steps, DEFAULT_INPUT_SIZE
from model_loader import load_smp_model
from utils import postprocess_model_mask, overlay_mask_on_image, dummy_mask_generator
from report_generator import generate_abcd_pdf_bytes

st.set_page_config(page_title="Skin Lesion Segmentation", layout="wide")
MODEL_PATH = Path("../model/best_model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.sidebar.header("⚙️ Preprocess & Model")
do_hair = st.sidebar.checkbox("Hair removal", True)
do_vignette = st.sidebar.checkbox("Vignette removal", True)
do_clahe = st.sidebar.checkbox("Apply CLAHE (LAB)", True)
normalize_input = st.sidebar.checkbox("Normalize input (ImageNet)", False)

input_w = int(st.sidebar.number_input("Model input width", min_value=64, max_value=2048, value=int(DEFAULT_INPUT_SIZE[0])))
input_h = int(st.sidebar.number_input("Model input height", min_value=64, max_value=2048, value=int(DEFAULT_INPUT_SIZE[1])))
threshold = float(st.sidebar.slider("Mask threshold", min_value=0.05, max_value=0.95, value=0.5, step=0.01))

backbone = st.sidebar.text_input("smp backbone (for state_dict fallback)", value="efficientnet-b3")
encoder_weights_choice = st.sidebar.selectbox("Encoder weights", options=["imagenet", "None"], index=0)
encoder_weights = None if encoder_weights_choice == "None" else "imagenet"

@st.cache_resource
def load_model_cached(path: Path, backbone_name: str, enc_weights: Optional[str]):
    return load_smp_model(path, backbone_name, enc_weights)

model, model_loaded, model_msg = load_model_cached(MODEL_PATH, backbone, encoder_weights)
st.sidebar.write("Model loaded:", model_loaded)
st.sidebar.write(model_msg)
st.sidebar.write("Device:", DEVICE)

st.title("🩺 Skin Lesion Segmentation — Upload & Webcam")
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Input (Upload / Webcam)")
with col_right:
    st.subheader("Segmentation / Outputs")

def run_inference_on_pil(pil_img: Image.Image) -> Dict[str, Any]:
    out: Dict[str, Any] = {"pil_mask": None, "meta": None, "final_preview": None, "used_model": False}
    try:
        tensor, meta = preprocess_for_model(
            pil_img,
            size=(input_w, input_h),
            do_hair_removal=do_hair,
            do_vignette_mask=do_vignette,
            do_clahe=do_clahe,
            normalize=normalize_input
        )
    except Exception:
        meta_preview = preprocess_pil_steps(pil_img, do_hair_removal=do_hair, do_vignette_mask=do_vignette, do_clahe=do_clahe)
        final_preview = meta_preview.get("final_preview", pil_img).resize((input_w, input_h))
        import torchvision.transforms as T
        transform = T.Compose([T.ToTensor()] + ([T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])] if normalize_input else []))
        tensor = transform(final_preview).unsqueeze(0)
        meta = {
            "orig_size": pil_img.size,
            "cropped_size": final_preview.size,
            "bbox": (0,0,pil_img.size[0], pil_img.size[1]),
            "pil_intermediates": meta_preview
        }

    if isinstance(tensor, tuple) and len(tensor) == 2:
        tensor, meta = tensor

    if meta is None:
        preview_meta = preprocess_pil_steps(pil_img, do_hair_removal=do_hair, do_vignette_mask=do_vignette, do_clahe=do_clahe)
        final_preview = preview_meta.get("final_preview", pil_img).resize((input_w, input_h))
        meta = {"orig_size": pil_img.size, "cropped_size": final_preview.size, "bbox": (0,0,pil_img.size[0], pil_img.size[1]), "pil_intermediates": preview_meta}

    out["meta"] = meta
    out["final_preview"] = meta["pil_intermediates"].get("final_preview", Image.fromarray(np.array(pil_img)).resize((input_w, input_h)))

    if model_loaded and model is not None and tensor is not None:
        try:
            if not isinstance(tensor, torch.Tensor):
                import torchvision.transforms as T
                tensor = T.ToTensor()(out["final_preview"]).unsqueeze(0)
                if normalize_input:
                    import torchvision.transforms as transforms
                    tensor = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])(tensor[0]).unsqueeze(0)
            tensor = tensor.to(DEVICE)
            model.eval()
            with torch.no_grad():
                pred = model(tensor)
            pil_mask = postprocess_model_mask(pred, meta, threshold)
            out["pil_mask"] = pil_mask
            out["used_model"] = True
            return out
        except Exception as e:
            st.sidebar.write("Model inference failed; falling back to dummy mask. Error: " + str(e))
            out["used_model"] = False

    try:
        crop_preview = meta["pil_intermediates"].get("cropped", out["final_preview"])
        out["pil_mask"] = dummy_mask_generator(crop_preview).convert("L")
        x1,y1,x2,y2 = meta.get("bbox", (0,0,out["final_preview"].size[0], out["final_preview"].size[1]))
        full_mask = Image.new("L", meta["orig_size"], 0)
        small = out["pil_mask"].resize((x2-x1, y2-y1), resample=Image.NEAREST)
        full_mask.paste(small, (x1,y1))
        out["pil_mask"] = full_mask
    except Exception:
        arr = np.array(pil_img.convert("L"))
        th = int(arr.mean())
        m = (arr > th).astype(np.uint8) * 255
        out["pil_mask"] = Image.fromarray(m, mode="L")
    return out

# Upload flow
uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg","jpeg","png"])
if uploaded is not None:
    try:
        pil = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error("Failed to read uploaded image: " + str(e))
        pil = None

    if pil is not None:
        with col_left:
            st.image(pil, caption="Uploaded image", use_column_width=True)

        if st.button("Run model on uploaded image"):
            st.info("Running preprocessing + model...")
            t0 = time.time()
            result = run_inference_on_pil(pil)
            t_total = time.time() - t0

            pil_mask = result["pil_mask"]
            used_model = result["used_model"]
            meta = result["meta"]

            overlay = overlay_mask_on_image(pil, pil_mask)
            with col_right:
                st.image(overlay, caption=f"Overlay (used_model={used_model})", use_column_width=True)

            try:
                steps = meta["pil_intermediates"]
                st.markdown("**Preprocessing steps**")
                cols = st.columns(5)
                keys = ["original", "hair_removed", "mask_full", "cropped", "clahe_cropped"]
                for c, k in zip(cols, keys):
                    if k in steps:
                        c.image(steps[k], width=140)
            except Exception:
                pass

            st.success(f"Done ({t_total:.2f}s)")

            buf = io.BytesIO()
            pil_mask.save(buf, format="PNG")
            buf.seek(0)
            st.download_button("Download mask (PNG)", data=buf, file_name="mask.png", mime="image/png")

            try:
                pdf_bytes = generate_abcd_pdf_bytes(pil, pil_mask, classification=None, pixels_per_mm=None)
                st.download_button("Download ABCD report (PDF)", data=pdf_bytes, file_name="abcd_report.pdf", mime="application/pdf")
            except Exception as e:
                st.sidebar.write("Failed to create ABCD report: " + str(e))

# Webcam flow
st.markdown("---")
st.header("📸 Webcam capture")
cam_file = st.camera_input("Use your webcam to take a picture")
auto_run = st.checkbox("Auto-run model when camera image captured", value=True)

if cam_file is not None:
    try:
        cam_bytes = cam_file.getvalue()
        cam_pil = Image.open(io.BytesIO(cam_bytes)).convert("RGB")
    except Exception as e:
        st.error("Failed to read camera image: " + str(e))
        cam_pil = None

    if cam_pil is not None:
        with col_left:
            st.image(cam_pil, caption="Camera capture", use_column_width=True)

        run_now = auto_run or st.button("Run model on camera image")
        if run_now:
            st.info("Running preprocessing + model on camera image...")
            t0 = time.time()
            result = run_inference_on_pil(cam_pil)
            t_total = time.time() - t0

            pil_mask = result["pil_mask"]
            used_model = result["used_model"]
            meta = result["meta"]

            overlay = overlay_mask_on_image(cam_pil, pil_mask)
            with col_right:
                st.image(overlay, caption=f"Overlay (used_model={used_model})", use_column_width=True)

            try:
                steps = meta["pil_intermediates"]
                st.markdown("**Preprocessing steps**")
                cols = st.columns(5)
                keys = ["original", "hair_removed", "mask_full", "cropped", "clahe_cropped"]
                for c, k in zip(cols, keys):
                    if k in steps:
                        c.image(steps[k], width=140)
            except Exception:
                pass

            st.success(f"Done ({t_total:.2f}s)")

            buf = io.BytesIO()
            pil_mask.save(buf, format="PNG")
            buf.seek(0)
            st.download_button("Download webcam mask (PNG)", data=buf, file_name="webcam_mask.png", mime="image/png")

            try:
                pdf_bytes = generate_abcd_pdf_bytes(cam_pil, pil_mask, classification=None, pixels_per_mm=None)
                st.download_button("Download ABCD report (PDF)", data=pdf_bytes, file_name="abcd_report_webcam.pdf", mime="application/pdf")
            except Exception as e:
                st.sidebar.write("Failed to create ABCD report: " + str(e))
