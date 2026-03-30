import os
import json
import hashlib
import asyncio
import logging
from io import BytesIO

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Plant Disease Detection API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

model = None
classes = []
remedies = {}
prediction_cache = {}

@app.on_event("startup")
async def startup_event():
    global model, classes, remedies

    for fname in ["model.pth", "classes.json", "remedies.json"]:
        if not os.path.exists(fname):
            raise RuntimeError(f"Required file '{fname}' not found.")

    with open("classes.json") as f:
        classes = json.load(f)
    logger.info(f"Loaded classes: {classes}")

    with open("remedies.json") as f:
        remedies = json.load(f)
    logger.info("Loaded remedies.json")

    num_classes = len(classes)
    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()
    logger.info("Model loaded and set to eval mode")

    dummy = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        model(dummy)
    logger.info("Model warmup complete — ready to serve")


def run_inference(contents: bytes) -> dict:
    image_hash = hashlib.md5(contents).hexdigest()
    if image_hash in prediction_cache:
        logger.info(f"Cache hit: {image_hash[:8]}")
        return prediction_cache[image_hash]

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("invalid_image")

    img_tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    predicted_class = classes[predicted_idx.item()]
    confidence_val = round(confidence.item(), 4)

    result = {
        "prediction": predicted_class,
        "confidence": confidence_val,
        "remedy_info": remedies.get(predicted_class, {})
    }

    prediction_cache[image_hash] = result
    return result


@app.get("/")
def home():
    return {"message": "Plant Disease Detection API is running"}


@app.post("/predict")
@limiter.limit("10/minute")
async def predict(request: Request, file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image file too large. Max size is 10MB."
        )

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, run_inference, contents)
    except ValueError as e:
        if str(e) == "invalid_image":
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image file."
            )
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Inference failed. Please try again."
        )

    logger.info(
        f"Prediction: {result['prediction']} "
        f"({result['confidence']*100:.1f}%)"
    )
    return result