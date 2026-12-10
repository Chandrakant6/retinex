

"""
DR grading inference using standalone LiteRT.

Grad-CAM disabled for the LiteRT deployment.
Existing API response structure is preserved.
"""

import hashlib
import json
import os
import random

import cv2
import numpy as np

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
_interpreter = None
_input_details = None
_output_details = None

_config = {"temperature": 1.0, "referable_threshold": 0.5}
IMG_SIZE = 224


def init_model():
    """Load LiteRT once at startup. Falls back to mock if unavailable."""
    global USE_TFLITE, _interpreter
    global _input_details, _output_details, _config

    try:
        from ai_edge_litert.interpreter import Interpreter

        if not os.path.exists(CHECKPOINT_PATH):
            raise FileNotFoundError(CHECKPOINT_PATH)

        _interpreter = Interpreter(model_path=CHECKPOINT_PATH)
        _interpreter.allocate_tensors()

        _input_details = _interpreter.get_input_details()
        _output_details = _interpreter.get_output_details()

        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH) as f:
                _config.update(json.load(f))

        USE_TFLITE = True
        print(f"[ml_model] LiteRT model loaded: {CHECKPOINT_PATH}")

    except Exception as e:
        USE_TFLITE = False
        print(f"[ml_model] LiteRT unavailable ({e}); using mock predictor")


def _preprocess(original_path):
    """Use the exact original model preprocessing."""
    import model_def

    resized_rgb, x = model_def.preprocess_image_file(original_path)
    return resized_rgb, x[None, ...]


def predict(original_path: str, enhanced_path: str, out_dir: str) -> dict:
    if USE_TFLITE:
        try:
            return _predict_tflite(original_path, enhanced_path, out_dir)
        except Exception as e:
            print(f"[ml_model] LiteRT inference failed ({e}); using mock")

    return _predict_mock(original_path, enhanced_path, out_dir)


def _predict_tflite(original_path, enhanced_path, out_dir):
    _, x = _preprocess(original_path)

    _interpreter.set_tensor(_input_details[0]["index"], x)
    _interpreter.invoke()

    probs = _interpreter.get_tensor(_output_details[0]["index"])[0]

    # Apply temperature calibration to probabilities.
    # This is an approximation when the model outputs softmax probabilities.
    temperature = max(float(_config["temperature"]), 1e-6)

    if temperature != 1.0:
        logits = np.log(np.maximum(probs, 1e-7))
        logits = logits / temperature
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()

    level = int(np.argmax(probs))
    referable_score = float(probs[2:].sum())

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
            "cam_lesion_overlap_pct": None,
            "consistent": consistent,
            "notes": notes,
        },
        "gradcam_path": None,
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
