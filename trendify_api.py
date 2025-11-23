"""
06_trendify_api.py
-------------------
FastAPI backend for Trendify:
- Text prediction
- Image prediction
- Combined prediction
- Ready for Render Deployment
- SAP Build Apps can call these endpoints directly

Run locally:
    uvicorn 06_trendify_api:app --reload --port 8000
"""

import io
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from trendify_core import TrendifyEngine   # Step 05 file


# ======================================================
# INITIALIZE ENGINE
# ======================================================

engine = TrendifyEngine()

# ======================================================
# FASTAPI INITIALIZATION
# ======================================================

app = FastAPI(
    title="Trendify API",
    description="AI-driven hashtag + platform recommender",
    version="1.0.0",
)

# Enable cross-origin (important for SAP Build)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Allow all origins (Render public API)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================
# DATA MODELS
# ======================================================

class TextInput(BaseModel):
    prompt: str
    top_k: int = 5


# ======================================================
# ENDPOINT 1 — TEXT-ONLY PREDICTION
# ======================================================

@app.post("/predict_text")
def predict_text(data: TextInput):
    """
    Input:
        { "prompt": "luxury fashion dinner outfit", "top_k": 5 }

    Output:
        predicted_hashtags, recommended_platform, platform_engagement
    """
    result = engine.recommend(
        prompt=data.prompt,
        mode="text",
        top_k=data.top_k,
    )
    return result


# ======================================================
# ENDPOINT 2 — IMAGE-ONLY PREDICTION
# ======================================================

@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...), top_k: int = Form(5)):
    """
    Upload an image file
    """

    contents = await file.read()  # bytes
    img_bytes = io.BytesIO(contents)

    # Save temporarily
    temp_path = "temp_upload_image.jpg"
    with open(temp_path, "wb") as f:
        f.write(img_bytes.getvalue())

    result = engine.recommend(
        image_path=temp_path,
        mode="image",
        top_k=top_k,
    )

    return result


# ======================================================
# ENDPOINT 3 — TEXT + IMAGE COMBINED
# ======================================================

@app.post("/predict_both")
async def predict_both(
    prompt: str = Form(...),
    file: UploadFile = File(...),
    top_k: int = Form(5),
):
    """
    Text + Image combination for best accuracy.
    """

    contents = await file.read()
    temp_path = "temp_upload_image.jpg"
    with open(temp_path, "wb") as f:
        f.write(contents)

    result = engine.recommend(
        prompt=prompt,
        image_path=temp_path,
        mode="both",
        top_k=top_k,
    )

    return result


# ======================================================
# ROOT
# ======================================================

@app.get("/")
def home():
    return {
        "message": "Trendify API is running.",
        "endpoints": {
            "/predict_text": "POST — text only",
            "/predict_image": "POST — image only",
            "/predict_both": "POST — text + image",
        },
    }


# ======================================================
# RUN LOCAL SERVER
# ======================================================
if __name__ == "__main__":
    uvicorn.run("trendify_api:app", host="0.0.0.0", port=8000, reload=True)

