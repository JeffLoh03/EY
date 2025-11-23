"""
Trendify Core Engine (Render-Optimized Version)
Avoids heavy text embedding computation during startup.
Embeddings are built lazily on first request and cached in memory.
"""

import os
import re
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from difflib import SequenceMatcher


CSV_PATH = "combined_social_dataset.csv"
TAG_LIST_FILE = "final_tags.txt"
IMAGE_MODEL_PATH = "clean_image_model.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


HASHTAG_REGEX = re.compile(r"#?[A-Za-z][A-Za-z]+")


def clean_nan_str(x):
    if not isinstance(x, str):
        return ""
    if x.strip().lower() in {"nan", "none", "null"}:
        return ""
    return x


def extract_hashtags_strong(text: str) -> str:
    if not isinstance(text, str):
        return ""

    cleaned = (
        text.replace("[", " ")
            .replace("]", " ")
            .replace(",", " ")
            .replace("'", " ")
            .replace('"', " ")
    )

    tokens = HASHTAG_REGEX.findall(cleaned.lower())
    tags = ["#" + t.lstrip("#") for t in tokens]
    return " ".join(dict.fromkeys(tags))


def safe_div(a, b):
    return a / b if b and b > 0 else 0


def fuzzy_match(text, tag, thresh=0.6):
    if not isinstance(text, str):
        return False

    t = tag.lower().replace("#", "")
    txt = text.lower()

    if t in txt:
        return True

    for w in txt.split():
        if SequenceMatcher(None, w, t).ratio() >= thresh:
            return True

    return False


def canonical_platform(raw: str) -> str:
    if not isinstance(raw, str):
        return "other"

    s = raw.strip().lower()

    if s in {"instagram", "insta", "ig"}:
        return "instagram"
    if s in {"twitter", "x"}:
        return "twitter"
    if s in {"tiktok", "youtube", "yt", "tiktok/youtube"}:
        return "tiktok/youtube"
    if s in {"facebook", "fb"}:
        return "facebook"

    return s or "other"


class TrendifyEngine:

    def __init__(self):
        print("📘 Loading dataset...")
        self.df = pd.read_csv(CSV_PATH, low_memory=False)
        print("Dataset:", self.df.shape)

        self.prepare_hashtags()
        self.build_engagement()

        self.text_model = None
        self.corpus = None
        self.corpus_embeddings = None

        self.load_image_model()

        print("✅ Trendify Core ready (Render Optimized). Embeddings will be computed on first request.")

    # ------------------------------------------------------
    # Hashtags
    # ------------------------------------------------------
    def prepare_hashtags(self):
        df = self.df

        if "text" not in df.columns:
            df["text"] = ""

        if "hashtags_combined" not in df.columns:
            df["hashtags_combined"] = ""

        df["text"] = df["text"].apply(clean_nan_str)
        df["hashtags_combined"] = df["hashtags_combined"].apply(clean_nan_str)

        def combine(row):
            raw_ht = row["hashtags_combined"]
            raw_txt = row["text"]
            merged = f"{raw_ht} {raw_txt}"
            return extract_hashtags_strong(merged)

        df["hashtags_combined"] = df.apply(combine, axis=1)

        print("\n🔧 Sample cleaned hashtags:")
        print(df["hashtags_combined"].head(10))

    # ------------------------------------------------------
    # Engagement
    # ------------------------------------------------------
    def build_engagement(self):
        df = self.df

        for col in ["likes", "comments", "shares", "views"]:
            if col not in df.columns:
                df[col] = 0

        df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0)
        df["comments"] = pd.to_numeric(df["comments"], errors="coerce").fillna(0)
        df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0)
        df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0)

        df["engagement"] = df.apply(
            lambda r: safe_div(
                r["likes"] + r["comments"] + r["shares"],
                r["views"] if r["views"] != 0 else 1
            ),
            axis=1,
        )

        if "platform" not in df.columns:
            df["platform"] = "unknown"

        df["platform_canonical"] = df["platform"].astype(str).apply(canonical_platform)

        print("📊 Engagement metrics ready")

    # ------------------------------------------------------
    # Lazy embedding loading
    # ------------------------------------------------------
    def ensure_text_embeddings(self):
        if self.corpus_embeddings is not None:
            return  # Already built

        print("🧠 Building text embeddings (lazy load)...")

        if self.text_model is None:
            self.text_model = SentenceTransformer("all-MiniLM-L6-v2")

        df = self.df
        corpus = df["hashtags_combined"].astype(str)

        empty = corpus.str.strip() == ""
        if empty.any():
            corpus[empty] = df.loc[empty, "text"].astype(str)

        self.corpus = corpus.tolist()
        self.corpus_embeddings = self.text_model.encode(
            self.corpus,
            convert_to_tensor=True,
            show_progress_bar=True
        )

        print("✨ Text embeddings ready.")

    # ------------------------------------------------------
    # Image Model
    # ------------------------------------------------------
    def load_image_model(self):
        print("🖼 Loading image tags...")
        with open(TAG_LIST_FILE, "r", encoding="utf-8") as f:
            self.tags = [x.strip() for x in f.readlines()]

        print("🖼 Loading image model...")
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        base.fc = nn.Sequential(
            nn.Linear(base.fc.in_features, len(self.tags)),
            nn.Sigmoid()
        )
        state = torch.load(IMAGE_MODEL_PATH, map_location=DEVICE)
        base.load_state_dict(state)

        self.img_model = base.to(DEVICE).eval()

        self.img_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    # ------------------------------------------------------
    # Text Prediction
    # ------------------------------------------------------
    def predict_text(self, prompt, top_k):
        self.ensure_text_embeddings()

        emb = self.text_model.encode(prompt, convert_to_tensor=True)
        scores = util.cos_sim(emb, self.corpus_embeddings)[0]

        idx = scores.topk(min(top_k * 5, len(scores))).indices.tolist()

        found = []
        for i in idx:
            for w in self.corpus[i].split():
                if w.startswith("#"):
                    found.append(w)

        found = list(dict.fromkeys(found))[:top_k]

        if not found:
            found = extract_hashtags_strong(prompt).split()[:top_k]

        return found

    # ------------------------------------------------------
    # Image Prediction
    # ------------------------------------------------------
    def predict_image(self, path, top_k):
        img = Image.open(path).convert("RGB")
        x = self.img_tf(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred = self.img_model(x).cpu().numpy()[0]

        idx = pred.argsort()[-top_k:][::-1]
        return [self.tags[i] for i in idx]

    # ------------------------------------------------------
    # Platform Recommendation
    # ------------------------------------------------------
    def recommend_platform(self, tags):
        df = self.df

        if not tags:
            return None, {p: 0.0 for p in ["instagram", "twitter", "tiktok/youtube", "facebook"]}

        mask = df["hashtags_combined"].apply(
            lambda x: any(fuzzy_match(x, t) for t in tags)
        )

        matched = df[mask]

        if matched.empty:
            return None, {p: 0.0 for p in ["instagram", "twitter", "tiktok/youtube", "facebook"]}

        grouped = matched.groupby("platform_canonical")["engagement"].mean().to_dict()

        metrics = {
            p: float(grouped.get(p, 0.0))
            for p in ["instagram", "twitter", "tiktok/youtube", "facebook"]
        }

        for p, v in grouped.items():
            if p not in metrics:
                metrics[p] = float(v)

        best = None if all(v == 0 for v in metrics.values()) else max(metrics, key=metrics.get)
        return best, metrics

    # ------------------------------------------------------
    # Master Recommend
    # ------------------------------------------------------
    def recommend(self, prompt=None, image_path=None, mode="text", top_k=5):
        if mode == "text":
            tags = self.predict_text(prompt, top_k)

        elif mode == "image":
            tags = self.predict_image(image_path, top_k)

        elif mode == "both":
            t1 = self.predict_text(prompt, top_k) if prompt else []
            t2 = self.predict_image(image_path, top_k) if image_path else []
            tags = list(dict.fromkeys(t1 + t2))[:top_k]

        else:
            raise ValueError("Mode must be 'text', 'image', or 'both'")

        best, metrics = self.recommend_platform(tags)

        return {
            "predicted_hashtags": tags,
            "recommended_platform": best,
            "platform_engagement": metrics
        }
