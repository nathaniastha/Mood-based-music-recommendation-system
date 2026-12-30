"""
FastAPI Server for Mood-Based Music Recommender
Connects KNN Machine Learning Engine and Generative AI (LLM) Engine with modern REST API.
"""

import os
import sys
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add current folder to path
sys.path.append(os.path.dirname(__file__))

from ml_engine import recommender, MOOD_PRESETS, FEATURE_KEYS
from llm_engine import llm_engine

app = FastAPI(
    title="Mood-Based Music Recommender",
    description="Generative AI & Machine Learning Powered Music Recommendation System",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# Request Models
class RecommendRequest(BaseModel):
    prompt: Optional[str] = None
    preset: Optional[str] = None
    custom_vector: Optional[Dict[str, float]] = None
    k: int = 6
    metric: str = "cosine"

class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    current_vector: Dict[str, float]
    k: int = 6
    metric: str = "cosine"

class ApiKeyRequest(BaseModel):
    api_key: str

# API Endpoints
@app.post("/api/recommend")
async def get_recommendations(req: RecommendRequest):
    try:
        query_analysis = {}
        target_vector = None

        # 1. Natural Language Prompt via LLM
        if req.prompt and len(req.prompt.strip()) > 0:
            query_analysis = llm_engine.analyze_mood_prompt(req.prompt.strip())
            target_vector = {
                "valence": query_analysis.get("valence", 0.5),
                "energy": query_analysis.get("energy", 0.5),
                "danceability": query_analysis.get("danceability", 0.5),
                "acousticness": query_analysis.get("acousticness", 0.5),
                "instrumentalness": query_analysis.get("instrumentalness", 0.1),
                "tempo": query_analysis.get("tempo", 115.0),
                "speechiness": 0.05,
                "liveness": 0.10
            }
        # 2. Preset Selection
        elif req.preset and req.preset in MOOD_PRESETS:
            preset_data = MOOD_PRESETS[req.preset]
            target_vector = dict(preset_data)
            query_analysis = {
                "mood_title": preset_data["label"],
                "detected_mood_category": preset_data["label"],
                "emotion_tags": [req.preset, "calibrated", "harmonic"],
                "reasoning": preset_data["description"]
            }
        # 3. Custom Vector Sliders
        elif req.custom_vector:
            target_vector = req.custom_vector
            query_analysis = {
                "mood_title": "Custom Acoustic Signature",
                "detected_mood_category": "Custom Vector",
                "emotion_tags": ["custom", "tailored", "user-defined"],
                "reasoning": "Acoustic parameters manually tuned via interactive control deck."
            }
        else:
            # Default to Euphoric
            target_vector = dict(MOOD_PRESETS["euphoric"])
            query_analysis = {
                "mood_title": "Euphoric Radiance",
                "detected_mood_category": "Euphoric",
                "emotion_tags": ["joyful", "vibrant", "energetic"],
                "reasoning": "Default initial acoustic coordinates."
            }

        # Override with any custom sliders if supplied alongside prompt
        if req.custom_vector and req.prompt:
            for k_feat, v_val in req.custom_vector.items():
                target_vector[k_feat] = v_val

        # Run KNN Recommendation
        knn_res = recommender.recommend(
            query_features=target_vector,
            k=req.k,
            metric=req.metric
        )

        # Generate LLM Narrative & Vibe Story
        user_input_label = req.prompt if req.prompt else query_analysis.get("mood_title", "Custom Vibe")
        vibe_narrative = llm_engine.generate_vibe_narrative(
            user_prompt=user_input_label,
            mood_data=query_analysis,
            recommended_tracks=knn_res["results"]
        )

        return {
            "status": "success",
            "query_analysis": query_analysis,
            "target_vector": knn_res["query_vector"],
            "query_pca": knn_res["query_pca"],
            "metric": knn_res["metric"],
            "k": knn_res["k"],
            "recommendations": knn_res["results"],
            "vibe_narrative": vibe_narrative,
            "is_gemini_active": llm_engine.is_gemini_active()
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat")
async def chat_dj(req: ChatRequest):
    try:
        # LLM processes user feedback
        refine_res = llm_engine.chat_refine(
            conversation_history=req.messages,
            current_vector=req.current_vector
        )

        updated_vector = refine_res["vector_adjustment"]

        # Run fresh KNN with adjusted acoustic coordinates
        knn_res = recommender.recommend(
            query_features=updated_vector,
            k=req.k,
            metric=req.metric
        )

        return {
            "status": "success",
            "dj_reply": refine_res["reply"],
            "updated_vector": knn_res["query_vector"],
            "query_pca": knn_res["query_pca"],
            "recommendations": knn_res["results"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/mood-space")
async def get_mood_space():
    """Returns 2D PCA galaxy of all songs for interactive canvas visualization"""
    return {
        "status": "success",
        "tracks": recommender.get_all_tracks_pca(),
        "total": len(recommender.tracks),
        "presets": MOOD_PRESETS
    }

@app.get("/api/stats")
async def get_stats():
    """Returns model metrics and dataset statistics"""
    genres = {}
    moods = {}
    for t in recommender.tracks:
        g = t.get("genre", "Unknown")
        genres[g] = genres.get(g, 0) + 1
        m = t.get("mood_category", "Unknown")
        moods[m] = moods.get(m, 0) + 1

    return {
        "total_tracks": len(recommender.tracks),
        "features": FEATURE_KEYS,
        "pca_variance_explained": round(float(sum(recommender.pca.explained_variance_ratio_)), 4),
        "genres": genres,
        "mood_distribution": moods,
        "supported_metrics": ["cosine", "euclidean", "manhattan"],
        "is_gemini_active": llm_engine.is_gemini_active()
    }

@app.post("/api/config-key")
async def update_key(req: ApiKeyRequest):
    llm_engine.update_api_key(req.api_key)
    return {
        "status": "success",
        "is_gemini_active": llm_engine.is_gemini_active()
    }

# Mount Frontend static files
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def serve_index():
        index_file = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"message": "Frontend index.html not found"}
