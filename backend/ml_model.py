

"""
DR grading inference using standalone LiteRT.

Grad-CAM is computed in numpy (see gradcam.py) when the model was exported with
scripts/export_tflite.py; older single-output models still work, without it.
"""

import hashlib
import json
import os
import random

import cv2
import numpy as np

import gradcam
import lesions

BACKEND_DIR = os.path.dirname(__file__)
CHECKPOINT_PATH = os.path.join(BACKEND_DIR, "checkpoints", "model.tflite")
CONFIG_PATH = os.path.join(BACKEND_DIR, "config.json")

ICDR_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

RECOMMENDATIONS = {
    0: "Routine rescreen in 12 months",
    1: "Rescreen in 6-12 months",
    2: "Refer to ophthalmologist within 1 month",
    3: "Refer to ophthalmologist within 2 weeks",
    4: "Urgent referral (within days)",
}

RECOMMENDATION_CODES = {
    0: "routine_12mo",
    1: "routine_6to12mo",
    2: "refer_1mo",
    3: "refer_2wk",
    4: "urgent",
}

USE_TFLITE = False
USE_GRADCAM = False
_interpreter = None
_input_details = None
_output_details = None
_probs_idx = None   # tensor index of the class-probability output
_feat_idx = None    # tensor index of the last-conv feature maps (for Grad-CAM)
_head = None        # numpy Dense head used to compute Grad-CAM

_config = {"temperature": 1.0, "referable_threshold": 0.5}
IMG_SIZE = 224


def init_model():
    """Load LiteRT once at startup. Falls back to mock if unavailable."""
    global USE_TFLITE, USE_GRADCAM, _interpreter, _probs_idx, _feat_idx, _head
    global _input_details, _output_details, _config

    USE_GRADCAM, _probs_idx, _feat_idx, _head = False, None, None, None

    try:
        from ai_edge_litert.interpreter import Interpreter

        if not os.path.exists(CHECKPOINT_PATH):
            raise FileNotFoundError(CHECKPOINT_PATH)

        _interpreter = Interpreter(model_path=CHECKPOINT_PATH)
        _interpreter.allocate_tensors()

        _input_details = _interpreter.get_input_details()
        _output_details = _interpreter.get_output_details()

        # Outputs are identified by shape: (1, 5) = probabilities,
        # (1, H, W, C) = last-conv feature maps (only in models exported
        # with scripts/export_tflite.py).
        for d in _output_details:
            if len(d["shape"]) == 2:
                _probs_idx = d["index"]
            elif len(d["shape"]) == 4:
                _feat_idx = d["index"]
        if _probs_idx is None:
            raise RuntimeError("model has no (1, 5) probability output")

        head_path = os.path.join(os.path.dirname(CHECKPOINT_PATH), "head_weights.npz")
        why_off = None
        if _feat_idx is None:
            why_off = "model.tflite has no feature-map output (old export; re-run scripts/export_tflite.py)"
        elif not os.path.exists(head_path):
            why_off = f"{head_path} not found"
        else:
            head = gradcam.GradCamHead(head_path)
            shape = next(d["shape"] for d in _output_details if d["index"] == _feat_idx)
            h, w, c = (int(v) for v in shape[1:])
            if head.W1.shape[0] != (h // 2) * (w // 2) * c or head.W2.shape[1] != 5:
                why_off = "head_weights.npz does not match model.tflite (files from different exports?)"
            else:
                _head, USE_GRADCAM = head, True

        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH) as f:
                _config.update(json.load(f))

        USE_TFLITE = True
        print(f"[ml_model] LiteRT model loaded: {CHECKPOINT_PATH} (Grad-CAM {'on' if USE_GRADCAM else 'off: ' + why_off})")

    except Exception as e:
        USE_TFLITE = False
        print(f"[ml_model] LiteRT unavailable ({e}); using mock predictor")


def _preprocess(original_path):
    img = cv2.imread(original_path)
    if img is None:
        raise ValueError(f"could not read image: {original_path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb, (rgb.astype(np.float32) / 255.0)[None, ...]


def predict(original_path, enhanced_path, out_dir):
    if USE_TFLITE:
        return _predict_tflite(original_path, enhanced_path, out_dir)
    return _predict_mock(original_path, enhanced_path, out_dir)

def _resize_heatmap(heatmap, size_hw):
    h, w = size_hw
    return cv2.resize(heatmap, (w, h))


def _blend_heatmap(rgb_img, heatmap_resized):
    colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return (0.55 * rgb_img + 0.45 * colored).astype(np.uint8)


def _attention_overlap(evidence_raw, enhanced_path, heatmap):
    """Share of detected microaneurysm/hemorrhage points that fall inside the
    model's attention region (heatmap > 0.5), or None if no points."""
    pts = evidence_raw["points"]["microaneurysms"] + evidence_raw["points"]["hemorrhages"]
    if not pts:
        return None
    eh, ew = cv2.imread(enhanced_path).shape[:2]
    h224 = _resize_heatmap(heatmap, (IMG_SIZE, IMG_SIZE))
    inside = 0
    for px, py in pts:
        x = min(max(int(px * IMG_SIZE / ew), 0), IMG_SIZE - 1)
        y = min(max(int(py * IMG_SIZE / eh), 0), IMG_SIZE - 1)
        inside += h224[y, x] > 0.5
    return round(100.0 * inside / len(pts), 1)


def _predict_tflite(original_path, enhanced_path, out_dir):
    _, x = _preprocess(original_path)

    _interpreter.set_tensor(_input_details[0]["index"], x)
    _interpreter.invoke()
    probs = _interpreter.get_tensor(_probs_idx)[0]
    temperature = max(float(_config["temperature"]), 1e-6)

    feats = None
    if USE_GRADCAM:
        # Exact temperature scaling: recompute logits from the feature maps.
        feats = _interpreter.get_tensor(_feat_idx)[0]
        z = _head.logits(feats) / temperature
        z -= z.max()
        probs = np.exp(z) / np.exp(z).sum()
    elif temperature != 1.0:
        # Approximation: only softmax probabilities are available.
        z = np.log(np.maximum(probs, 1e-7)) / temperature
        z -= z.max()
        probs = np.exp(z) / np.exp(z).sum()

    level = int(np.argmax(probs))
    referable_score = float(probs[2:].sum())

    lesions_path = os.path.join(out_dir, "lesions.png")
    evidence_raw = lesions.detect(enhanced_path, lesions_path)

    gradcam_path, overlap_pct = None, None
    notes = []
    consistent = lesions.rule_based_level_floor(evidence_raw) <= level
    if not consistent:
        notes.append(
            f"Lesion evidence suggests at least level "
            f"{lesions.rule_based_level_floor(evidence_raw)}, model graded level {level}."
        )

    if feats is not None:
        heatmap = _head.cam(feats, level)
        full_rgb = cv2.cvtColor(cv2.imread(original_path), cv2.COLOR_BGR2RGB)
        overlay = _blend_heatmap(full_rgb, _resize_heatmap(heatmap, full_rgb.shape[:2]))
        gradcam_path = os.path.join(out_dir, "gradcam.png")
        cv2.imwrite(gradcam_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        overlap_pct = _attention_overlap(evidence_raw, enhanced_path, heatmap)
        if overlap_pct is not None and overlap_pct < 30:
            consistent = False
            notes.append("Most detected lesions fall outside the model's attention region.")

    return {
        "icdr_level": level,
        "icdr_label": ICDR_LABELS[level],
        "referable": referable_score >= _config["referable_threshold"],
        "referable_score": round(referable_score, 3),
        "confidence": round(float(probs.max()), 3),
        "probabilities": [round(float(p), 3) for p in probs],
        "recommendation": RECOMMENDATIONS[level],
        "recommendation_code": RECOMMENDATION_CODES[level],
        "evidence": {
            "microaneurysm_count": evidence_raw["microaneurysm_count"],
            "hemorrhage_count": evidence_raw["hemorrhage_count"],
            "exudate_area_pct": evidence_raw["exudate_area_pct"],
            "cam_lesion_overlap_pct": overlap_pct,
            "consistent": consistent,
            "notes": notes,
        },
        "gradcam_path": gradcam_path,
        "lesions_path": lesions_path,
        "engine": "litert",
    }


def _predict_mock(original_path, enhanced_path, out_dir):
    """Deterministic mock fallback without synthetic Grad-CAM."""

    seed = int(
        hashlib.md5(open(original_path, "rb").read()).hexdigest(), 16
    ) % (2**32)

    rng = random.Random(seed)

    level = rng.choices(
        [0, 1, 2, 3, 4],
        weights=[35, 25, 25, 10, 5]
    )[0]

    probs = np.full(5, 0.03)
    probs[level] = 0.6 + rng.random() * 0.3
    probs /= probs.sum()

    lesions_path = os.path.join(out_dir, "lesions.png")
    evidence_raw = lesions.detect(enhanced_path, lesions_path)

    floor = lesions.rule_based_level_floor(evidence_raw)
    consistent = floor <= level

    notes = []
    if not consistent:
        notes.append(
            f"Lesion evidence suggests at least level {floor}, "
            f"model graded level {level}."
        )

    notes.append("MOCK PREDICTION — no trained model loaded.")

    return {
        "icdr_level": level,
        "icdr_label": ICDR_LABELS[level],
        "referable": float(probs[2:].sum()) >= _config["referable_threshold"],
        "referable_score": round(float(probs[2:].sum()), 3),
        "confidence": round(float(probs.max()), 3),
        "probabilities": [round(float(p), 3) for p in probs],
        "recommendation": RECOMMENDATIONS[level],
        "recommendation_code": RECOMMENDATION_CODES[level],
        "evidence": {
            "microaneurysm_count": evidence_raw["microaneurysm_count"],
            "hemorrhage_count": evidence_raw["hemorrhage_count"],
            "exudate_area_pct": evidence_raw["exudate_area_pct"],
            "cam_lesion_overlap_pct": None,
            "consistent": consistent,
            "notes": notes,
        },
        "gradcam_path": None,
        "lesions_path": lesions_path,
        "engine": "mock",
    }
