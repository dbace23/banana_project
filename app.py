import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
from datetime import datetime
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
SAVE_DIR = "data"
CUSTOM_MODEL_PATH = "banana_quality.pt"

LABEL_OPTIONS = [
    "unripe",
    "almost_ripe",
    "ready_to_send",
    "overripe_reject",
    "damaged_bruised",
    "uncertain_glare",
]

STATUS_TO_FOLDER = {
    "❌ Reject / Overripe": "overripe_reject",
    "🟢 Unripe": "unripe",
    "✅ Ready to Send": "ready_to_send",
    "🟡 Almost Ripe": "almost_ripe",
}

# =========================
# STREAMLIT SETUP
# =========================
st.set_page_config(page_title="Banana QA Checker", layout="centered")

st.title("🍌 Banana QA Checker")
st.caption("Camera QA app + online pretrained model + manual correction + dataset saving.")


# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    if os.path.exists(CUSTOM_MODEL_PATH):
        st.info("Using your trained model: banana_quality.pt")
        return YOLO(CUSTOM_MODEL_PATH), "custom"

    st.warning("banana_quality.pt not found. Using online pretrained YOLO model first.")
    return YOLO("yolov8n-cls.pt"), "pretrained"


# =========================
# RULE-BASED FALLBACK
# =========================
def analyze_banana_color(image: Image.Image):
    img = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    yellow_mask = cv2.inRange(hsv, (18, 50, 50), (38, 255, 255))
    green_mask = cv2.inRange(hsv, (35, 35, 35), (85, 255, 255))
    brown_mask = cv2.inRange(hsv, (5, 40, 20), (25, 255, 130))

    total = img.shape[0] * img.shape[1]

    yellow = np.sum(yellow_mask > 0) / total
    green = np.sum(green_mask > 0) / total
    brown = np.sum(brown_mask > 0) / total

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    glare = np.mean(gray > 235)

    if brown > 0.08:
        status = "❌ Reject / Overripe"
        action = "Do manual QA. Banana may be bruised or too ripe."
    elif green > yellow:
        status = "🟢 Unripe"
        action = "Do not send yet. Likely needs more than 1 day."
    elif yellow > 0.12 and brown < 0.04:
        status = "✅ Ready to Send"
        action = "Banana looks good for delivery."
    else:
        status = "🟡 Almost Ripe"
        action = "Likely ready in around 1 day."

    return status, action, yellow, green, brown, glare


# =========================
# MODEL PREDICTION
# =========================
def predict_with_model(model, image: Image.Image, model_type: str):
    results = model(image)
    probs = results[0].probs

    raw_label = model.names[int(probs.top1)]
    confidence = float(probs.top1conf)

    if model_type == "custom":
        final_default = raw_label if raw_label in LABEL_OPTIONS else "uncertain_glare"
    else:
        # Pretrained ImageNet model does not know your QA labels.
        # This is only a rough bootstrap.
        PRETRAINED_MAPPING = {
            "banana": "ready_to_send",
        }
        final_default = PRETRAINED_MAPPING.get(raw_label, "uncertain_glare")

    return raw_label, confidence, final_default


# =========================
# SAVE IMAGE
# =========================
def save_image(image: Image.Image, final_label: str):
    folder_path = os.path.join(SAVE_DIR, final_label)
    os.makedirs(folder_path, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{final_label}_{timestamp}.jpg"
    save_path = os.path.join(folder_path, filename)

    image.convert("RGB").save(save_path, quality=95)
    return save_path


# =========================
# APP
# =========================
model, model_type = load_model()

image_file = st.camera_input("Take banana photo")

if image_file:
    image = Image.open(image_file)
    st.image(image, use_container_width=True)

    st.divider()
    st.write("## Prediction")

    try:
        raw_label, model_confidence, model_default_label = predict_with_model(
            model=model,
            image=image,
            model_type=model_type,
        )

        st.subheader(f"Model prediction: {raw_label}")
        st.write(f"Model confidence: `{model_confidence:.2%}`")
        st.write(f"Suggested QA label: `{model_default_label}`")

    except Exception as e:
        st.error(f"Model prediction failed: {e}")
        model_default_label = "uncertain_glare"

    st.divider()
    st.write("## Color Rule Check")

    status, action, yellow, green, brown, glare = analyze_banana_color(image)

    st.subheader(status)
    st.write(action)

    if glare > 0.08:
        st.warning("⚠️ Lower confidence because plastic glare is high.")
    else:
        st.info("Color rule confidence is acceptable for MVP.")

    st.write("### Color Scores")
    st.write(f"Yellow ratio: `{yellow:.3f}`")
    st.write(f"Green ratio: `{green:.3f}`")
    st.write(f"Brown / bruise ratio: `{brown:.3f}`")
    st.write(f"Plastic glare ratio: `{glare:.3f}`")

    color_default_label = STATUS_TO_FOLDER.get(status, "uncertain_glare")

    st.divider()
    st.write("## Validate & Save")

    default_label = model_default_label

    if default_label == "uncertain_glare" and color_default_label != "uncertain_glare":
        default_label = color_default_label

    final_label = st.selectbox(
        "Confirm / Correct Label",
        LABEL_OPTIONS,
        index=LABEL_OPTIONS.index(default_label),
    )

    if st.button("💾 Save photo"):
        save_path = save_image(image, final_label)
        st.success(f"Saved to `{save_path}`")