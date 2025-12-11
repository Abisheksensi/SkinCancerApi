# model_loader.py
from pathlib import Path
from typing import Optional, Tuple, Dict
import torch

try:
    import segmentation_models_pytorch as smp  # type: ignore
except Exception:
    smp = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _default_model_path() -> Path:
    return (Path(__file__).parent.parent / "model" / "best_model.pth").resolve()


def _try_variants(name: str) -> list:
    variants = []
    dash = name.replace("_", "-")
    under = name.replace("-", "_")
    variants.extend([dash, under])
    variants.extend([f"timm-{dash}", f"timm-{under}", f"tf_{under}", f"tf-{under}"])
    seen = []
    out = []
    for v in variants:
        if v not in seen:
            seen.append(v)
            out.append(v)
    return out


def _autodetect_encoder_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Optional[str]:
    keys = " ".join(state_dict.keys()).lower()
    candidates = [
        "efficientnet_b3", "efficientnet-b3", "efficientnet_b0", "efficientnet-b0",
        "resnet34", "resnet50", "tu-efficientnet_b0", "mobilenet_v2", "densenet121",
    ]
    for cand in candidates:
        if cand.replace("-", "_") in keys or cand.replace("_", "-") in keys or cand in keys:
            return cand.replace("_", "-")
    return None


def load_smp_model(path: Optional[Path] = None,
                   backbone: Optional[str] = "efficientnet-b3",
                   encoder_weights: Optional[str] = "imagenet") -> Tuple[Optional[object], bool, str]:
    if path is None:
        path = _default_model_path()
    else:
        path = Path(path)

    if not path.exists():
        return None, False, f"Model file not found at {path}"

    # Try TorchScript first
    try:
        m = torch.jit.load(str(path), map_location=DEVICE)
        m.to(DEVICE)
        m.eval()
        return m, True, f"Loaded TorchScript model via torch.jit.load from {path}"
    except Exception as e:
        torchscript_err = str(e)

    # Try torch.load
    try:
        obj = torch.load(str(path), map_location=DEVICE)
    except Exception as e:
        return None, False, f"torch.load failed for {path}: {e}"

    # If it's an nn.Module already
    if isinstance(obj, torch.nn.Module):
        try:
            obj.to(DEVICE).eval()
            return obj, True, "Loaded torch.nn.Module from file (torch.load)"
        except Exception as e:
            return None, False, f"Loaded nn.Module but failed to initialize: {e}"

    # Try to find a state_dict
    state_dict = None
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model", "net", "state"):
            if key in obj and isinstance(obj[key], dict):
                state_dict = obj[key]
                break
        if state_dict is None and all(isinstance(v, torch.Tensor) for v in obj.values()):
            state_dict = obj

    if not isinstance(state_dict, dict):
        return None, False, (
            "Unrecognized checkpoint format. Tried torch.jit.load and torch.load. "
            f"torch.jit.load error: {torchscript_err if 'torchscript_err' in locals() else 'n/a'}."
        )

    # Need smp to instantiate model
    if smp is None:
        return None, False, (
            "Found state_dict but segmentation-models-pytorch (smp) not installed. "
            "Install with: python -m pip install segmentation-models-pytorch timm"
        )

    # If backbone not provided, attempt autodetect
    if backbone is None:
        autodetected = _autodetect_encoder_from_state_dict(state_dict)
        if autodetected:
            backbone = autodetected

    if backbone:
        candidates = _try_variants(backbone)
    else:
        candidates = ["efficientnet-b3", "resnet34", "resnet50", "efficientnet-b0"]

    last_exc = None
    for enc_name in candidates:
        try:
            model = smp.UnetPlusPlus(
                encoder_name=enc_name,
                encoder_weights=encoder_weights if encoder_weights in (None, "imagenet") else None,
                in_channels=3,
                classes=1,
                activation=None,
            )
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            model.to(DEVICE).eval()
            msg = f"Instantiated smp.UnetPlusPlus encoder={enc_name} (strict=False). missing={len(missing)} unexpected={len(unexpected)}"
            return model, True, msg
        except Exception as e:
            last_exc = e
            continue

    return None, False, f"Failed to instantiate smp.UnetPlusPlus with tried names {candidates}. Last error: {last_exc}"
