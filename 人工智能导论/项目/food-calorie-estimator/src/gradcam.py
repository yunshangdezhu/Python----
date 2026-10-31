"""Grad-CAM heatmap generation and food portion estimation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.labels import NUM_CLASSES
from src.model import build_model
from src.utils import OUTPUTS_DIR, MODELS_DIR, build_eval_transform, get_device, load_image_rgb

logger = logging.getLogger(__name__)


def get_target_layer(model):
    if hasattr(model, "features"):
        return model.features[-1]
    raise ValueError("Unsupported model architecture")


def generate_gradcam(
    image,
    model=None,
    model_path=None,
    output_path=None,
    target_class=None,
):
    """Generate Grad-CAM heatmap and save overlay image."""
    if output_path is None:
        output_path = OUTPUTS_DIR / "gradcam.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = get_device()
    if model is None:
        if model_path is None:
            model_path = MODELS_DIR / "best_model.pth"
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model = build_model(num_classes=NUM_CLASSES).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pil_img = load_image_rgb(image)
    transform = build_eval_transform()
    tensor = transform(pil_img).unsqueeze(0).to(device)

    # Try pytorch-grad-cam first
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image

        target_layers = [get_target_layer(model)]
        with GradCAM(model=model, target_layers=target_layers) as cam_engine:
            grayscale = cam_engine(input_tensor=tensor, targets=None)
            grayscale = grayscale[0, :]
        rgb_img = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
        visualization = show_cam_on_image(rgb_img, grayscale, use_rgb=True)
        Image.fromarray(visualization).save(output_path)
        logger.info("Grad-CAM saved -> %s", output_path)
        return grayscale
    except Exception as exc:
        logger.info("Using pure-PyTorch Grad-CAM (%s)", exc)
        return _fallback_gradcam(model, tensor, pil_img, output_path, target_class)


def _fallback_gradcam(model, tensor, pil_img, output_path, target_class=None):
    """Pure-PyTorch Grad-CAM with proper upsampling."""
    activations = {}
    gradients = {}
    target_layer = get_target_layer(model)

    def _forward_hook(module, inp, out):
        activations["value"] = out.detach()

    def _full_backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    h1 = target_layer.register_forward_hook(_forward_hook)
    h2 = target_layer.register_full_backward_hook(_full_backward_hook)

    tensor = tensor.clone().requires_grad_(True)
    output = model(tensor)

    if target_class is None:
        target_class = int(output.argmax(dim=1).item())

    model.zero_grad()
    output[0, target_class].backward()

    acts = activations["value"][0]       # (C, H, W) e.g. (1280, 7, 7)
    grads = gradients["value"][0]        # (C, H, W)
    weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
    cam = (weights * acts).sum(dim=0).relu()  # (H, W) e.g. (7, 7)

    # Normalize
    cam = cam / (cam.max() + 1e-8)

    # Upsample to 224x224
    cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()    # (224, 224)

    h1.remove()
    h2.remove()

    # Build overlay
    rgb = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
    heatmap = _apply_colormap(cam)
    overlay = (0.45 * rgb + 0.55 * heatmap).clip(0, 1)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(output_path)
    logger.info("Grad-CAM saved -> %s", output_path)
    return cam


def _apply_colormap(gray):
    """Map [0,1] grayscale to blue-red heatmap (H,W,3)."""
    r = np.clip(1.5 * gray - 0.3, 0, 1)
    g = np.clip(1.5 * (1 - np.abs(gray - 0.5) * 2), 0, 1) * gray * 2
    b = np.clip(1.5 * (1 - gray) - 0.3, 0, 1)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def estimate_portion_from_image(image):
    """Estimate food portion (grams) from visible food area."""
    pil = load_image_rgb(image).resize((224, 224))
    arr = np.array(pil, dtype=np.float32) / 255.0

    max_c = arr.max(axis=2)
    min_c = arr.min(axis=2)
    v = max_c
    s = np.where(max_c > 0, (max_c - min_c) / (max_c + 1e-8), 0)

    mask = (v > 0.15) & (v < 0.98) & (s > 0.08)

    try:
        import cv2
        kernel = np.ones((5, 5), np.uint8)
        mask_u8 = (mask * 255).astype(np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
        area_ratio = float(mask_u8.mean() / 255.0)
    except Exception:
        area_ratio = float(mask.mean())

    area_ratio = max(0.05, min(area_ratio, 0.95))
    estimated_g = round((50.0 + area_ratio * 450.0) / 10.0) * 10
    estimated_g = max(50.0, min(estimated_g, 500.0))

    logger.info("Portion: area=%.2f -> %.0fg", area_ratio, estimated_g)
    return estimated_g, area_ratio
