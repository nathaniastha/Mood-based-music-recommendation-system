"""
Machine Learning Engine for Mood Based Music Recommender
Implements:
- K-Nearest Neighbors (KNN) in multi-dimensional acoustic space
- StandardScaler / Normalization
- PCA (Principal Component Analysis) for 2D Mood Space projection
- Distance metrics (Cosine, Euclidean, Manhattan)
- Real-time similarity scoring and feature delta analysis
"""

import json
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

FEATURE_KEYS = [
    "valence",
    "energy",
    "danceability",
    "acousticness",
    "instrumentalness",
    "tempo_norm",
    "speechiness",
    "liveness"
]

# Standard Mood Presets for rapid calibration
MOOD_PRESETS = {
    "euphoric": {
        "valence": 0.92,
        "energy": 0.88,
        "danceability": 0.82,
        "acousticness": 0.05,
        "instrumentalness": 0.10,
        "tempo": 128.0,
        "speechiness": 0.06,
        "liveness": 0.18,
        "label": "Euphoric / Joyful",
        "description": "High energy, radiant positivity, uptempo beats and danceable grooves."
    },
    "melancholic": {
        "valence": 0.18,
        "energy": 0.28,
        "danceability": 0.42,
        "acousticness": 0.82,
        "instrumentalness": 0.05,
        "tempo": 80.0,
        "speechiness": 0.04,
        "liveness": 0.10,
        "label": "Melancholic / Nostalgic",
        "description": "Introspective, poignant melodies with acoustic warmth and low valence."
    },
    "zen": {
        "valence": 0.28,
        "energy": 0.10,
        "danceability": 0.20,
        "acousticness": 0.94,
        "instrumentalness": 0.92,
        "tempo": 62.0,
        "speechiness": 0.03,
        "liveness": 0.09,
        "label": "Zen / Deep Calm",
        "description": "Tranquil ambient textures, zero friction, meditative acoustic/instrumental spaces."
    },
    "chill": {
        "valence": 0.60,
        "energy": 0.45,
        "danceability": 0.74,
        "acousticness": 0.65,
        "instrumentalness": 0.65,
        "tempo": 85.0,
        "speechiness": 0.06,
        "liveness": 0.10,
        "label": "Chill / Lo-Fi Study",
        "description": "Warm vinyl crackle, relaxed downtempo beats, cozy harmonic progressions."
    },
    "cyberpunk": {
        "valence": 0.40,
        "energy": 0.82,
        "danceability": 0.66,
        "acousticness": 0.03,
        "instrumentalness": 0.60,
        "tempo": 125.0,
        "speechiness": 0.05,
        "liveness": 0.14,
        "label": "Moody Cyberpunk / Synth",
        "description": "Dark neon analog synthesizers, driving arpeggios, atmospheric nocturnal drive."
    },
    "workout": {
        "valence": 0.52,
        "energy": 0.96,
        "danceability": 0.78,
        "acousticness": 0.01,
        "instrumentalness": 0.15,
        "tempo": 135.0,
        "speechiness": 0.18,
        "liveness": 0.25,
        "label": "Intense Workout / Hype",
        "description": "Maximum adrenaline, heavy bass impact, high tempo, unrelenting drive."
    },
    "romantic": {
        "valence": 0.65,
        "energy": 0.44,
        "danceability": 0.70,
        "acousticness": 0.50,
        "instrumentalness": 0.02,
        "tempo": 95.0,
        "speechiness": 0.06,
        "liveness": 0.10,
        "label": "Romantic Soul / R&B",
        "description": "Silky vocals, warm basslines, sensual rhythmic pocket and sweet chords."
    },
    "dark_academia": {
        "valence": 0.22,
        "energy": 0.38,
        "danceability": 0.35,
        "acousticness": 0.90,
        "instrumentalness": 0.85,
        "tempo": 95.0,
        "speechiness": 0.04,
        "liveness": 0.10,
        "label": "Dark Academia / Focus",
        "description": "Ornate classical strings, contemplative piano arpeggios, evocative historical depth."
    }
}

class MusicRecommenderKNN:
    def __init__(self, data_path=None):
        if not data_path:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            data_path = os.path.join(base_dir, "data", "music_dataset.json")
        
        self.data_path = data_path
        self.tracks = []
        self.feature_matrix = None
        self.scaler = MinMaxScaler()
        self.pca = PCA(n_components=2, random_state=42)
        self.pca_coordinates = []
        self.metric_models = {}
        
        self.load_and_fit()

    def _normalize_tempo(self, tempo):
        # Normalize 50 to 200 BPM to [0, 1]
        return float(np.clip((tempo - 50.0) / 150.0, 0.0, 1.0))

    def _denormalize_tempo(self, tempo_norm):
        return float(tempo_norm * 150.0 + 50.0)

    def extract_vector(self, track_or_mood):
        """Extract 8-dimensional normalized feature vector"""
        tempo = track_or_mood.get("tempo", 110.0)
        tempo_norm = track_or_mood.get("tempo_norm", self._normalize_tempo(tempo))
        
        return [
            float(track_or_mood.get("valence", 0.5)),
            float(track_or_mood.get("energy", 0.5)),
            float(track_or_mood.get("danceability", 0.5)),
            float(track_or_mood.get("acousticness", 0.5)),
            float(track_or_mood.get("instrumentalness", 0.1)),
            float(tempo_norm),
            float(track_or_mood.get("speechiness", 0.05)),
            float(track_or_mood.get("liveness", 0.10))
        ]

    def load_and_fit(self):
        """Loads dataset and fits KNN models and PCA space"""
        with open(self.data_path, "r", encoding="utf-8") as f:
            self.tracks = json.load(f)

        raw_features = []
        for track in self.tracks:
            vec = self.extract_vector(track)
            raw_features.append(vec)

        self.feature_matrix = np.array(raw_features)
        
        # Fit PCA 2D for mood space visualization
        pca_coords = self.pca.fit_transform(self.feature_matrix)
        self.pca_coordinates = pca_coords.tolist()

        # Attach PCA coordinates to tracks
        for idx, track in enumerate(self.tracks):
            track["pca_x"] = round(float(pca_coords[idx][0]), 4)
            track["pca_y"] = round(float(pca_coords[idx][1]), 4)

        # Fit KNN models for different distance metrics
        for metric in ["cosine", "euclidean", "manhattan"]:
            model = NearestNeighbors(
                n_neighbors=min(20, len(self.tracks)),
                metric=metric,
                algorithm="brute" if metric == "cosine" else "auto"
            )
            model.fit(self.feature_matrix)
            self.metric_models[metric] = model

        print(f"[ML Engine] Fitted KNN models on {len(self.tracks)} tracks across 8 dimensions. PCA variance explained: {round(float(sum(self.pca.explained_variance_ratio_)), 3)}")

    def project_query_pca(self, query_vector):
        """Project user mood query into 2D PCA space"""
        vec_arr = np.array(query_vector).reshape(1, -1)
        coords = self.pca.transform(vec_arr)[0]
        return round(float(coords[0]), 4), round(float(coords[1]), 4)

    def recommend(self, query_features, k=6, metric="cosine"):
        """
        Recommends K nearest songs to the query feature vector
        query_features: dict with keys (valence, energy, etc.) OR list of 8 floats
        """
        if isinstance(query_features, dict):
            query_vector = self.extract_vector(query_features)
        else:
            query_vector = list(query_features)

        metric = metric.lower()
        if metric not in self.metric_models:
            metric = "cosine"

        model = self.metric_models[metric]
        query_arr = np.array(query_vector).reshape(1, -1)
        
        # Query KNN
        distances, indices = model.kneighbors(query_arr, n_neighbors=min(k, len(self.tracks)))
        
        distances = distances[0]
        indices = indices[0]

        # Project query to 2D PCA
        query_pca_x, query_pca_y = self.project_query_pca(query_vector)

        recommendations = []
        for dist, idx in zip(distances, indices):
            track = dict(self.tracks[idx])
            dist_val = float(dist)

            # Similarity calculation
            if metric == "cosine":
                similarity_pct = max(0.0, min(100.0, (1.0 - dist_val) * 100.0))
            elif metric == "euclidean":
                # Max theoretical euclidean distance in 8-dim unit hypercube is sqrt(8) ~ 2.828
                similarity_pct = max(0.0, min(100.0, (1.0 - (dist_val / 2.828)) * 100.0))
            else: # manhattan
                similarity_pct = max(0.0, min(100.0, (1.0 - (dist_val / 8.0)) * 100.0))

            # Feature comparison deltas
            track_vec = self.extract_vector(track)
            feature_deltas = {}
            for i, feat_name in enumerate(FEATURE_KEYS):
                feature_deltas[feat_name] = round(float(track_vec[i] - query_vector[i]), 3)

            recommendations.append({
                "track": track,
                "distance": round(dist_val, 4),
                "similarity_score": round(similarity_pct, 1),
                "metric_used": metric,
                "feature_deltas": feature_deltas
            })

        return {
            "query_vector": {FEATURE_KEYS[i]: round(query_vector[i], 3) for i in range(len(FEATURE_KEYS))},
            "query_pca": {"x": query_pca_x, "y": query_pca_y},
            "metric": metric,
            "k": k,
            "results": recommendations
        }

    def get_all_tracks_pca(self):
        """Returns 2D PCA positions and basic info for all tracks for the interactive map"""
        return [
            {
                "id": t["id"],
                "title": t["title"],
                "artist": t["artist"],
                "genre": t["genre"],
                "mood_category": t["mood_category"],
                "color_accent": t["color_accent"],
                "valence": t["valence"],
                "energy": t["energy"],
                "pca_x": t["pca_x"],
                "pca_y": t["pca_y"]
            }
            for t in self.tracks
        ]

# Global singleton
recommender = MusicRecommenderKNN()

if __name__ == "__main__":
    test_result = recommender.recommend(MOOD_PRESETS["melancholic"], k=5, metric="cosine")
    print(f"Top 5 recommendations for Melancholic preset:")
    for r in test_result["results"]:
        print(f"- {r['track']['title']} by {r['track']['artist']} (Similarity: {r['similarity_score']}%, Dist: {r['distance']})")
