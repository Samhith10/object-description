import os, io, time, random, requests
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

from config import HF_API_KEY

DETECTION_MODEL = "facebook/detr-resnet-50"
DETECTION_API = f"https://router.huggingface.co/hf-inference/models/{DETECTION_MODEL}"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}"
}

print("📷 Loading image captioning model (local)...")

cap_model = VisionEncoderDecoderModel.from_pretrained(
    "nlpconnect/vit-gpt2-image-captioning"
)
cap_processor = VitImageProcessor.from_pretrained(
    "nlpconnect/vit-gpt2-image-captioning"
)

cap_tokenizer = AutoTokenizer.from_pretrained(
    "nlpconnect/vit-gpt2-image-captioning",
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cap_model.to(device)

# =================== UTILITIES ===================
def load_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except:
        return ImageFont.load_default()

# =================== OBJECT DETECTION ===================
def detect_objects(image_bytes):
    response = requests.post(
        DETECTION_API,
        headers=HEADERS,
        files={"inputs": image_bytes},
        timeout=60
    )

    if response.status_code != 200:
        raise RuntimeError(f"Detection API Error {response.status_code}")

    return response.json()

# =================== IMAGE CAPTIONING ===================
def generate_caption(image: Image.Image):
    pixel_values = cap_processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)
    (function) max_length: Any
    output_ids = cap_model.generate(pixel_values, max_length=20)
    caption = cap_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return caption

# =================== DRAW RESULTS ===================
def draw_boxes(image, detections, threshold=0.5):
    draw = ImageDraw.Draw(image)
    font = load_font()
    colors = {}

    for det in detections:
        score = det.get("score", 0)
        if score < threshold:
            continue

        label = det.get("label", "object")
        box = det["box"]

        x1, y1 = box["xmin"], box["ymin"]
        x2, y2 = box["xmax"], box["ymax"]

        if label not in colors:
            colors[label] = tuple(random.randint(80, 255) for _ in range(3))

        color = colors[label]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        text = f"{label} {int(score*100)}%"
        draw.text((x1, y1 - 15), text, fill=color, font=font)

# ========================= MAIN PIPELINE =========================
def main():
    image_path = "different images.avif"

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image path '{image_path}' does not exist.")