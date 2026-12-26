import os
import json
import time
import cv2
import numpy as np

# Set local KERAS_HOME before tensorflow import to avoid permission errors on restricted environments
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from utils.leaf_validator import (
    load_rgb_image,
    is_flat_or_non_foliage,
    validate_image_quality,
    validate_leaf,
)

# ==============================================================================
# Canonical Crop Mapping (PlantVillage + PlantDoc -> Unified Crop Names)
# ==============================================================================
def _pv_crop_name(label):
    if not label or label == "Not_A_Leaf":
        return None
    base = label.split("___")[0]
    low = base.lower()
    if low.startswith("corn"):
        return "Corn"
    if low.startswith("pepper"):
        return "Pepper"
    if low.startswith("cherry"):
        return "Cherry"
    return base


def _pd_crop_name(label):
    if not label:
        return None
    low = label.lower()
    if low.startswith("apple"):
        return "Apple"
    if low.startswith("bell_pepper"):
        return "Pepper"
    if low.startswith("blueberry"):
        return "Blueberry"
    if low.startswith("cherry"):
        return "Cherry"
    if low.startswith("corn"):
        return "Corn"
    if low.startswith("grape"):
        return "Grape"
    if low.startswith("peach"):
        return "Peach"
    if low.startswith("potato"):
        return "Potato"
    if low.startswith("raspberry"):
        return "Raspberry"
    if low.startswith("soyabean") or low.startswith("soybean"):
        return "Soybean"
    if low.startswith("squash"):
        return "Squash"
    if low.startswith("strawberry"):
        return "Strawberry"
    if low.startswith("tomato"):
        return "Tomato"
    return None


def normalize_crop_selection(selected_crop):
    """Maps dropdown / user crop strings to canonical crop names (or 'all')."""
    if not selected_crop:
        return "all"
    low = str(selected_crop).strip().lower()
    if low in ("all", "auto", "auto-detect", "none", ""):
        return "all"
    aliases = {
        "apple": "Apple",
        "blueberry": "Blueberry",
        "cherry": "Cherry",
        "corn": "Corn",
        "maize": "Corn",
        "corn / maize": "Corn",
        "grape": "Grape",
        "orange": "Orange",
        "citrus": "Orange",
        "citrus / orange": "Orange",
        "peach": "Peach",
        "pepper": "Pepper",
        "bell pepper": "Pepper",
        "chilli": "Pepper",
        "bell pepper / chilli": "Pepper",
        "potato": "Potato",
        "raspberry": "Raspberry",
        "soybean": "Soybean",
        "soyabean": "Soybean",
        "squash": "Squash",
        "strawberry": "Strawberry",
        "tomato": "Tomato",
    }
    if low in aliases:
        return aliases[low]
    for k, v in aliases.items():
        if k in low:
            return v
    return str(selected_crop).strip().title()


def format_pv_label(label):
    """Formats a raw PlantVillage class name into (crop_display, condition_display)."""
    if "___" in label:
        crop_raw, cond_raw = label.split("___", 1)
        crop_disp = _pv_crop_name(label) or crop_raw.replace("_", " ").strip()
        cond_disp = cond_raw.replace("_", " ").strip()
        if cond_disp.lower() == "healthy":
            cond_disp = "Healthy"
        return crop_disp, cond_disp
    return label.replace("_", " ").strip(), ""


# ==============================================================================
# 1. Model 1: PlantVillage (38 Disease/Healthy Classes + Not_A_Leaf)
# ==============================================================================
MODEL1_PATH = os.path.join(BASE_DIR, "models", "repaired_model.weights.h5")
LABEL1_PATH = os.path.join(BASE_DIR, "models", "class_indices.json")

print("Loading Model 1 (PlantVillage)...")
with open(LABEL1_PATH, "r") as f:
    class_indices = json.load(f)
index_to_class = {int(v): k for k, v in class_indices.items()}
NOT_A_LEAF_IDX = class_indices.get("Not_A_Leaf", None)

b1 = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
x1 = GlobalAveragePooling2D()(b1.output)
pred1 = Dense(len(class_indices), activation="softmax")(x1)
model = Model(inputs=b1.input, outputs=pred1)
model.load_weights(MODEL1_PATH)

@tf.function(reduce_retracing=True)
def _infer_m1(tensor_batch):
    return model(tensor_batch, training=False)

print("[OK] Model 1 loaded successfully!")

# Precompute PlantVillage crop -> class indices map
CROP_TO_PV_INDICES = {}
for idx, label in index_to_class.items():
    crop = _pv_crop_name(label)
    if crop:
        CROP_TO_PV_INDICES.setdefault(crop, []).append(idx)
SUPPORTED_CROPS = sorted(CROP_TO_PV_INDICES.keys())

# ==============================================================================
# 2. Model 2: PlantDoc (Real Field Crops & In-The-Wild Conditions, 28 Classes)
# ==============================================================================
MODEL2_PATH = os.path.join(BASE_DIR, "models", "plantdoc_model.weights.h5")
LABEL2_PATH = os.path.join(BASE_DIR, "models", "plantdoc_class_indices.json")

model2 = None
_infer_m2 = None
pd_indices = {}
pd_idx_to_class = {}

PLANTDOC_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

PD_CROP_TO_INDICES = {}
PD_PV_TARGETS = set(PLANTDOC_TO_PV.values())

if os.path.exists(MODEL2_PATH) and os.path.exists(LABEL2_PATH):
    try:
        print("Loading Model 2 (PlantDoc Field Model)...")
        with open(LABEL2_PATH, "r") as f:
            pd_indices = json.load(f)
        pd_idx_to_class = {int(v): k for k, v in pd_indices.items()}

        b2 = MobileNetV2(weights=None, include_top=False, input_shape=(224, 224, 3))
        x2 = GlobalAveragePooling2D()(b2.output)
        x2 = Dropout(0.2)(x2)
        x2 = Dense(256, activation="relu")(x2)
        pred2 = Dense(len(pd_indices), activation="softmax")(x2)
        model2 = Model(inputs=b2.input, outputs=pred2)
        model2.load_weights(MODEL2_PATH)

        @tf.function(reduce_retracing=True)
        def _infer_m2_fn(tensor_batch):
            return model2(tensor_batch, training=False)

        _infer_m2 = _infer_m2_fn

        for idx, label in pd_idx_to_class.items():
            crop = _pd_crop_name(label)
            if crop:
                PD_CROP_TO_INDICES.setdefault(crop, []).append(idx)

        print("[OK] Model 2 (PlantDoc) loaded successfully!")
    except Exception as e:
        print(f"Warning: Could not load Model 2: {e}")
        model2 = None
        _infer_m2 = None

# Warm up both compiled TensorFlow graphs once so the first user upload is fast
_dummy = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
_ = _infer_m1(_dummy)
if _infer_m2 is not None:
    _ = _infer_m2(_dummy)

# ==============================================================================
# Calibrated Thresholds (validated against 39 real/field/non-leaf images)
# ==============================================================================
CROP_MISMATCH_DETECT_MIN = 0.45    # Min fused prob of detected crop to declare mismatch
CROP_MISMATCH_SELECTED_MAX = 0.25  # Max fused prob allowed for selected crop to declare mismatch
CROP_MISMATCH_MODEL_MAX = 0.30     # Neither individual model supports selected crop >= 30%
LOW_CROP_CONFIDENCE_MIN = 0.40     # Below this in auto mode, refuse to force a crop
LOW_DISEASE_CONFIDENCE_MIN = 0.45  # Below this, show honest low-confidence warning

# Weighting for independent crop identification (sum = 1.0)
CROP_W_M1 = 0.55
CROP_W_M2 = 0.45


# ==============================================================================
# Single-Pass Image Analysis Helpers (zero redundant disk I/O)
# ==============================================================================
def _analyze_lesions(resized_256_rgb):
    """
    Computes necrotic lesion ratio and discrete dark/purple/brown spot count & area
    from an already-decoded 256x256 RGB PIL Image.
    """
    try:
        rgb_np = np.asarray(resized_256_rgb, dtype=np.uint8)
        hsv_pil = np.asarray(resized_256_rgb.convert("HSV"), dtype=np.float32)
        h = hsv_pil[:, :, 0] * (360.0 / 255.0)
        s = hsv_pil[:, :, 1] / 255.0
        v = hsv_pil[:, :, 2] / 255.0

        is_green = (h >= 35) & (h <= 160) & (s >= 0.15) & (v >= 0.15)
        is_necrotic = (h >= 10) & (h <= 32) & (s >= 0.28) & (v >= 0.10) & (v <= 0.65)
        n_green = int(np.sum(is_green))
        n_necrotic = int(np.sum(is_necrotic))
        necrosis_ratio = float(n_necrotic / (n_green + 1e-5))

        # Discrete purplish-red to dark brown spots on the leaf blade
        hsv_cv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
        green_mask = cv2.inRange(hsv_cv, np.array([25, 30, 30]), np.array([95, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        leaf_blade = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
        leaf_blade = cv2.dilate(leaf_blade, kernel, iterations=1)

        m1 = cv2.inRange(hsv_cv, np.array([0, 40, 20]), np.array([22, 255, 110]))
        m2 = cv2.inRange(hsv_cv, np.array([150, 40, 20]), np.array([180, 255, 110]))
        spot_mask = cv2.bitwise_or(m1, m2)
        leaf_spots = cv2.bitwise_and(spot_mask, spot_mask, mask=leaf_blade)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(leaf_spots)
        spots_count = 0
        total_spot_area = 0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if 4 <= area <= 400:
                spots_count += 1
                total_spot_area += int(area)

        return necrosis_ratio, n_green, n_necrotic, spots_count, total_spot_area
    except Exception:
        return 0.0, 0, 0, 0, 0


def check_leaf_necrosis(image_path):
    """Backward-compatible wrapper."""
    img = load_rgb_image(image_path).resize((256, 256))
    nec, n_green, n_nec, _, _ = _analyze_lesions(img)
    return nec, n_green, n_nec


def detect_leaf_spots(image_path):
    """Backward-compatible wrapper."""
    img = load_rgb_image(image_path).resize((256, 256))
    _, _, _, spots_count, total_area = _analyze_lesions(img)
    return spots_count, total_area


def _compute_crop_distributions(p1, p2):
    """
    Computes independent crop probability distributions from Model 1 and Model 2,
    then returns (fused_crop_probs, c1_probs, c2_probs).
    """
    c1_probs = {}
    for crop, idxs in CROP_TO_PV_INDICES.items():
        c1_probs[crop] = float(np.sum(p1[idxs]))
    s1 = sum(c1_probs.values())
    if s1 > 0:
        c1_probs = {k: v / s1 for k, v in c1_probs.items()}

    c2_probs = {}
    if p2 is not None and PD_CROP_TO_INDICES:
        for crop, idxs in PD_CROP_TO_INDICES.items():
            c2_probs[crop] = float(np.sum(p2[idxs]))
        s2 = sum(c2_probs.values())
        if s2 > 0:
            c2_probs = {k: v / s2 for k, v in c2_probs.items()}

    fused = {}
    for crop in SUPPORTED_CROPS:
        if p2 is not None and crop in PD_CROP_TO_INDICES:
            fused[crop] = CROP_W_M1 * c1_probs.get(crop, 0.0) + CROP_W_M2 * c2_probs.get(crop, 0.0)
        else:
            fused[crop] = c1_probs.get(crop, 0.0)

    sf = sum(fused.values())
    if sf > 0:
        fused = {k: v / sf for k, v in fused.items()}

    return fused, c1_probs, c2_probs


def _predict_disease_within_crop(crop, p1, p2, necrosis_ratio, spot_count, spot_area):
    """
    Predicts the disease/healthy state strictly WITHIN the validated crop,
    without allowing missing PlantDoc classes to crush Model 1's probabilities.

    Returns (best_label, best_prob_0_to_1, alternates_list[(label, pct)])
    """
    pv_idxs = CROP_TO_PV_INDICES.get(crop, [])
    if not pv_idxs:
        return None, 0.0, []

    # Conditional Model 1 distribution inside this crop (sums to 1.0)
    m1_sub = np.array([float(p1[i]) for i in pv_idxs], dtype=np.float64)
    m1_sum = float(np.sum(m1_sub))
    m1_cond = m1_sub / m1_sum if m1_sum > 1e-8 else np.ones(len(pv_idxs)) / len(pv_idxs)
    m1_labels = [index_to_class[i] for i in pv_idxs]

    top_m1_pos = int(np.argmax(m1_cond))
    top_m1_label = m1_labels[top_m1_pos]
    top_m1_prob = float(m1_cond[top_m1_pos])

    has_visible_lesions = (necrosis_ratio >= 0.005) or (spot_area >= 120) or (spot_count >= 10)
    is_visually_clean = (necrosis_ratio < 0.003) and (spot_area < 50) and (spot_count <= 2)

    # Check Model 2 conditional distribution inside this crop
    m2_cond = {}
    m2_crop_sum = 0.0
    m2_healthy_label = None
    if p2 is not None and crop in PD_CROP_TO_INDICES:
        for pd_idx in PD_CROP_TO_INDICES[crop]:
            pd_name = pd_idx_to_class[pd_idx]
            pv_target = PLANTDOC_TO_PV.get(pd_name)
            if pv_target in class_indices and _pv_crop_name(pv_target) == crop:
                prob = float(p2[pd_idx])
                m2_cond[pv_target] = m2_cond.get(pv_target, 0.0) + prob
                m2_crop_sum += prob
                if "healthy" in pv_target.lower():
                    m2_healthy_label = pv_target

    if m2_crop_sum > 1e-6:
        m2_cond = {k: v / m2_crop_sum for k, v in m2_cond.items()}
    else:
        m2_cond = {}

    # Case A: Clean foliage with zero visible lesions AND PlantDoc field model says Healthy
    # Counteracts PlantVillage lab-background bias (e.g. healthy Strawberry/Corn/Tomato in field).
    if is_visually_clean and m2_healthy_label and m2_cond.get(m2_healthy_label, 0.0) >= 0.50:
        final_dist = {}
        for pos, lbl in enumerate(m1_labels):
            if lbl == m2_healthy_label:
                final_dist[lbl] = max(m1_cond[pos], m2_cond[m2_healthy_label])
            else:
                final_dist[lbl] = m1_cond[pos] * (1.0 - m2_cond[m2_healthy_label])
        s = sum(final_dist.values())
        final_dist = {k: v / s for k, v in final_dist.items()}

    # Case B: Model 1 predicts a disease class NOT covered by PlantDoc (e.g. Strawberry___Leaf_scorch,
    # Apple___Black_rot) and leaf pixels confirm actual lesions/spots — preserve Model 1 directly
    # instead of letting Model 2's healthy-only class dilute the disease score.
    elif (
        "healthy" not in top_m1_label.lower()
        and top_m1_label not in PD_PV_TARGETS
        and has_visible_lesions
    ):
        final_dist = {m1_labels[pos]: float(m1_cond[pos]) for pos in range(len(m1_labels))}

    # Case C: Standard properly-normalized conditional fusion over shared classes
    elif m2_cond:
        # Weight Model 2 higher only when both models actually share the top disease classes
        w_m2 = 0.40 if len(m2_cond) > 1 else 0.25
        w_m1 = 1.0 - w_m2
        final_dist = {}
        for pos, lbl in enumerate(m1_labels):
            if lbl in m2_cond:
                final_dist[lbl] = w_m1 * m1_cond[pos] + w_m2 * m2_cond[lbl]
            else:
                # Keep Model 1 signal unpenalized for classes missing from Model 2
                final_dist[lbl] = m1_cond[pos]
        s = sum(final_dist.values())
        final_dist = {k: v / s for k, v in final_dist.items()}
    else:
        final_dist = {m1_labels[pos]: float(m1_cond[pos]) for pos in range(len(m1_labels))}

    ranked = sorted(final_dist.items(), key=lambda kv: kv[1], reverse=True)
    best_label, best_prob = ranked[0]
    alternates = [
        (lbl, round(prob * 100.0, 1))
        for lbl, prob in ranked[1:4]
        if prob * 100.0 >= 4.0
    ]
    return best_label, float(best_prob), alternates


# ==============================================================================
# Main Structured Prediction Pipeline (Steps 1–8)
# ==============================================================================
def predict_disease_detailed(image_path, selected_crop="all"):
    """
    Runs the complete validated inference workflow:
      1. Single-pass RGB decode + EXIF orientation
      2. Resolution & blur quality validation
      3. Leaf vs non-leaf biological validation
      4. Independent crop identification (Model 1 + Model 2, sum = 1.0)
      5. Cross-crop comparison against user-selected crop (stops on mismatch!)
      6. Disease classification strictly within matched crop
      7. Calibrated confidence & uncertainty validation
    """
    t_start = time.perf_counter()
    selected_canon = normalize_crop_selection(selected_crop)

    def _finish(payload):
        payload["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        payload["selected_crop"] = selected_canon
        return payload

    # Step 2a: Decode & validate format once
    try:
        pil_img = load_rgb_image(image_path)
    except ValueError as e:
        return _finish({
            "status": "error",
            "message": str(e),
            "crop": None,
            "disease": None,
            "raw_label": "Invalid_Image",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": 0.0,
            "alternates": [],
            "quality_metrics": {},
        })

    resized_256 = pil_img.resize((256, 256))

    # Step 2b: Fast non-foliage / flat-surface check FIRST so skies, walls, documents,
    # and indoor pets are reported as non-leaf rather than blurry.
    is_bad_surface, surf_reason = is_flat_or_non_foliage(resized_256)
    if is_bad_surface:
        return _finish({
            "status": "not_a_leaf",
            "message": surf_reason,
            "crop": None,
            "disease": None,
            "raw_label": f"Not_A_Leaf: {surf_reason}",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": 0.0,
            "alternates": [],
            "quality_metrics": {},
        })

    # Step 2c: Resolution & blur quality check BEFORE bokeh non-leaf check,
    # so genuinely blurry leaf photos ask for a clearer photo instead of saying "non-leaf".
    q_ok, q_type, q_msg, q_metrics = validate_image_quality(pil_img, resized_256=resized_256)
    if not q_ok:
        return _finish({
            "status": "blurry" if q_type == "blurry" else "invalid_quality",
            "message": q_msg,
            "crop": None,
            "disease": None,
            "raw_label": f"Quality_Issue: {q_msg}",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": 0.0,
            "alternates": [],
            "quality_metrics": q_metrics,
        })

    # Step 3: Full biological leaf & outdoor-bokeh validation
    is_leaf, leaf_reason = validate_leaf(pil_img, resized_256=resized_256)
    if not is_leaf:
        return _finish({
            "status": "not_a_leaf",
            "message": leaf_reason,
            "crop": None,
            "disease": None,
            "raw_label": f"Not_A_Leaf: {leaf_reason}",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": 0.0,
            "alternates": [],
            "quality_metrics": q_metrics,
        })

    # Prepare single 224x224 normalized tensor (matches train_multicrop.py rescale=1./255)
    resized_224 = pil_img.resize((224, 224))
    arr_224 = np.asarray(resized_224, dtype=np.float32) * (1.0 / 255.0)
    batch_tensor = tf.convert_to_tensor(np.expand_dims(arr_224, axis=0), dtype=tf.float32)

    # Step 4: Single fast pass through compiled MobileNetV2 models
    p1 = _infer_m1(batch_tensor).numpy()[0]
    p2 = _infer_m2(batch_tensor).numpy()[0] if _infer_m2 is not None else None

    # Secondary neural non-leaf guard (only triggers if Model 1 strongly flags Not_A_Leaf)
    fused_crop_probs, c1_probs, c2_probs = _compute_crop_distributions(p1, p2)
    ranked_crops = sorted(fused_crop_probs.items(), key=lambda kv: kv[1], reverse=True)
    detected_crop, detected_crop_prob = ranked_crops[0]
    m1_top_crop, m1_top_prob = max(c1_probs.items(), key=lambda kv: kv[1])
    m2_top_crop, m2_top_prob = max(c2_probs.items(), key=lambda kv: kv[1]) if c2_probs else (None, 0.0)
    crops_agree = (m2_top_crop == m1_top_crop) if m2_top_crop is not None else True

    if NOT_A_LEAF_IDX is not None and float(p1[NOT_A_LEAF_IDX]) >= 0.55 and detected_crop_prob < 0.55:
        return _finish({
            "status": "not_a_leaf",
            "message": "The uploaded image does not appear to be a supported crop leaf. Please upload a clear close-up leaf photo.",
            "crop": None,
            "disease": None,
            "raw_label": "Not_A_Leaf: Unsupported non-leaf image detected.",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": 0.0,
            "alternates": [],
            "quality_metrics": q_metrics,
        })

    # Unsupported crop selection guard
    if selected_canon != "all" and selected_canon not in SUPPORTED_CROPS:
        return _finish({
            "status": "unsupported_crop",
            "message": f"'{selected_canon}' is not currently in our 14 supported crops ({', '.join(SUPPORTED_CROPS)}).",
            "crop": detected_crop,
            "disease": None,
            "raw_label": f"Unsupported_Crop: {selected_canon}",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": round(detected_crop_prob * 100.0, 1),
            "alternates": [],
            "quality_metrics": q_metrics,
        })

    # Step 5 & 6: Independent Cross-Crop Validation (NEVER force mismatched crop!)
    if selected_canon != "all" and detected_crop != selected_canon:
        sel_fused = fused_crop_probs.get(selected_canon, 0.0)
        sel_m1 = c1_probs.get(selected_canon, 0.0)
        sel_m2 = c2_probs.get(selected_canon, 0.0) if selected_canon in c2_probs else 0.0
        max_sel_model = max(sel_m1, sel_m2)

        if (
            detected_crop_prob >= CROP_MISMATCH_DETECT_MIN
            and sel_fused < CROP_MISMATCH_SELECTED_MAX
            and max_sel_model < CROP_MISMATCH_MODEL_MAX
        ):
            msg = (
                f"Crop Mismatch! The uploaded image appears to be a {detected_crop} leaf "
                f"({detected_crop_prob * 100:.1f}% confidence), but you selected {selected_canon}. "
                f"Please select the correct crop."
            )
            return _finish({
                "status": "crop_mismatch",
                "message": msg,
                "crop": detected_crop,
                "disease": None,
                "raw_label": f"Crop_Mismatch: Detected {detected_crop}, selected {selected_canon}",
                "health_status": None,
                "confidence": round(detected_crop_prob * 100.0, 1),
                "crop_confidence": round(detected_crop_prob * 100.0, 1),
                "crops_agree": crops_agree,
                "alternates": [
                    (f"{c} leaf", round(p * 100.0, 1))
                    for c, p in ranked_crops[1:4]
                    if p * 100.0 >= 5.0
                ],
                "quality_metrics": q_metrics,
            })

    # Step 7: Determine target crop & run lesion analysis + disease classification
    target_crop = selected_canon if selected_canon != "all" else detected_crop

    # In auto mode, do not force a crop when crop certainty is too low
    if selected_canon == "all" and detected_crop_prob < LOW_CROP_CONFIDENCE_MIN:
        return _finish({
            "status": "low_confidence",
            "message": (
                "The leaf crop could not be identified with sufficient confidence "
                f"(top guess: {detected_crop} at {detected_crop_prob * 100:.1f}%). "
                "It may be an unsupported crop species or taken under challenging lighting/angle. "
                "Please upload a clearer close-up photo of a supported crop leaf."
            ),
            "crop": detected_crop,
            "disease": None,
            "raw_label": "Low_Confidence",
            "health_status": None,
            "confidence": round(detected_crop_prob * 100.0, 1),
            "crop_confidence": round(detected_crop_prob * 100.0, 1),
            "crops_agree": crops_agree,
            "alternates": [
                (f"{c} leaf", round(p * 100.0, 1))
                for c, p in ranked_crops[:3]
                if p * 100.0 >= 8.0
            ],
            "quality_metrics": q_metrics,
        })

    necrosis_ratio, _, _, spot_count, spot_area = _analyze_lesions(resized_256)
    best_label, cond_disease_prob, alts = _predict_disease_within_crop(
        target_crop, p1, p2, necrosis_ratio, spot_count, spot_area
    )

    if not best_label:
        return _finish({
            "status": "unsupported_crop",
            "message": "Unable to classify disease for this crop.",
            "crop": target_crop,
            "disease": None,
            "raw_label": "Unsupported_Crop",
            "health_status": None,
            "confidence": 0.0,
            "crop_confidence": round(detected_crop_prob * 100.0, 1),
            "alternates": [],
            "quality_metrics": q_metrics,
        })

    # Step 8: Honest calibrated confidence
    # When user selected a matching crop supported by at least one model, report the
    # disease certainty directly; in auto mode, check both crop & disease certainty.
    final_conf_pct = round(cond_disease_prob * 100.0, 2)
    crop_conf_pct = round(fused_crop_probs.get(target_crop, 0.0) * 100.0, 1)

    if cond_disease_prob < LOW_DISEASE_CONFIDENCE_MIN:
        return _finish({
            "status": "low_confidence",
            "message": (
                f"Prediction confidence is too low ({final_conf_pct:.1f}%) to reliably diagnose "
                f"this {target_crop} leaf. Please upload a clearer, well-lit close-up showing the "
                "leaf symptoms clearly."
            ),
            "crop": target_crop,
            "disease": None,
            "raw_label": "Low_Confidence",
            "health_status": None,
            "confidence": final_conf_pct,
            "crop_confidence": crop_conf_pct,
            "crops_agree": crops_agree,
            "alternates": alts,
            "quality_metrics": q_metrics,
        })

    crop_disp, cond_disp = format_pv_label(best_label)
    health_status = "Healthy" if "healthy" in best_label.lower() else "Diseased"

    return _finish({
        "status": "ok",
        "message": "OK",
        "crop": crop_disp,
        "disease": cond_disp,
        "raw_label": best_label,
        "health_status": health_status,
        "confidence": final_conf_pct,
        "crop_confidence": crop_conf_pct,
        "crops_agree": crops_agree,
        "m1_top_crop": m1_top_crop,
        "m1_top_prob": round(m1_top_prob * 100.0, 1),
        "m2_top_crop": m2_top_crop,
        "m2_top_prob": round(m2_top_prob * 100.0, 1),
        "alternates": alts,
        "quality_metrics": q_metrics,
        "lesion_metrics": {
            "necrosis_ratio": round(necrosis_ratio, 4),
            "spot_count": spot_count,
            "spot_area": spot_area,
        },
    })


def predict_disease(image_path, selected_crop="all", return_alternates=False):
    """
    Backward-compatible wrapper preserving (label, confidence[, alternates]).
    """
    details = predict_disease_detailed(image_path, selected_crop=selected_crop)
    label = details["raw_label"]
    conf = details["confidence"]
    alts = details.get("alternates", [])
    if return_alternates:
        return label, conf, alts
    return label, conf


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str)
    parser.add_argument("--crop", type=str, default="all")
    args = parser.parse_args()

    res = predict_disease_detailed(args.image_path, selected_crop=args.crop)
    print(json.dumps(res, indent=2))
