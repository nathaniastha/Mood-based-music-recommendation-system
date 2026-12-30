"""
Script to create the Jupyter Notebook Mood_Music_KNN_Model.ipynb
"""

import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Mood-Based Music Recommender System\n",
    "## Dual-Engine: K-Nearest Neighbors (KNN) & Generative AI (LLM)\n",
    "**Course**: Generative AI & Machine Learning  \n",
    "**Domain**: Audio Information Retrieval & Affective Computing  \n",
    "**Core Algorithms**: K-Nearest Neighbors, Principal Component Analysis (PCA), Cosine Metric, Generative Emotion Deconstruction"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 1. Mathematical Foundations\n",
    "\n",
    "#### Acoustic Feature Vector Space:\n",
    "Each musical track $T_i$ is mapped to an 8-dimensional unit hypercube:\n",
    "$$\\vec{v}_i = [\\text{valence}, \\text{energy}, \\text{danceability}, \\text{acousticness}, \\text{instrumentalness}, \\text{tempo}_{\\text{norm}}, \\text{speechiness}, \\text{liveness}]^T \\in [0, 1]^8$$\n",
    "\n",
    "#### Cosine Distance Metric:\n",
    "$$D_{\\text{cosine}}(\\vec{u}, \\vec{v}) = 1 - \\frac{\\vec{u} \\cdot \\vec{v}}{\\|\\vec{u}\\| \\|\\vec{v}\\|} = 1 - \\frac{\\sum_{j=1}^8 u_j v_j}{\\sqrt{\\sum_{j=1}^8 u_j^2} \\sqrt{\\sum_{j=1}^8 v_j^2}}$$\n",
    "\n",
    "#### Euclidean Metric:\n",
    "$$D_{\\text{euclidean}}(\\vec{u}, \\vec{v}) = \\sqrt{\\sum_{j=1}^8 (u_j - v_j)^2}$$\n",
    "\n",
    "#### Generative AI (LLM) Mapping Function:\n",
    "$$\\mathcal{F}_{\\text{LLM}}: \\text{Natural Language Prompt} \\to \\{\\vec{v}_{\\text{target}}, \\text{Emotion Tags}, \\text{Narrative}\\}$$"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import json\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "from sklearn.neighbors import NearestNeighbors\n",
    "from sklearn.decomposition import PCA\n",
    "from sklearn.preprocessing import MinMaxScaler\n",
    "\n",
    "# 1. Load Dataset\n",
    "with open('../data/music_dataset.json', 'r', encoding='utf-8') as f:\n",
    "    data = json.load(f)\n",
    "\n",
    "df = pd.DataFrame(data)\n",
    "print(f\"Loaded {len(df)} tracks across {df['mood_category'].nunique()} mood archetypes.\")\n",
    "df[['title', 'artist', 'genre', 'mood_category', 'valence', 'energy', 'tempo']].head(10)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Feature Extraction & Normalization"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "feature_cols = ['valence', 'energy', 'danceability', 'acousticness', 'instrumentalness', 'speechiness', 'liveness']\n",
    "# Normalize tempo to [0, 1]\n",
    "df['tempo_norm'] = np.clip((df['tempo'] - 50.0) / 150.0, 0.0, 1.0)\n",
    "all_features = feature_cols + ['tempo_norm']\n",
    "\n",
    "X = df[all_features].values\n",
    "print(f\"Feature matrix shape: {X.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3. Dimensionality Reduction with PCA (2D Mood Space Projection)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "pca = PCA(n_components=2, random_state=42)\n",
    "X_pca = pca.fit_transform(X)\n",
    "\n",
    "df['pca_x'] = X_pca[:, 0]\n",
    "df['pca_y'] = X_pca[:, 1]\n",
    "\n",
    "var_ratio = pca.explained_variance_ratio_\n",
    "print(f\"Explained Variance: PC1={var_ratio[0]:.2%}, PC2={var_ratio[1]:.2%}, Total={sum(var_ratio):.2%}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4. Training K-Nearest Neighbors (KNN) Models"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Model with Cosine Distance\n",
    "knn_cosine = NearestNeighbors(n_neighbors=5, metric='cosine', algorithm='brute')\n",
    "knn_cosine.fit(X)\n",
    "\n",
    "# Model with Euclidean Distance\n",
    "knn_euclidean = NearestNeighbors(n_neighbors=5, metric='euclidean', algorithm='auto')\n",
    "knn_euclidean.fit(X)\n",
    "\n",
    "print(\"Trained KNN models successfully on feature space.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 5. Testing Recommendation Inference with Sample Mood Vectors"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Sample Query: Late Night Cyberpunk Neon Drive (Energy=0.82, Valence=0.38, Acoustic=0.04)\n",
    "sample_query = np.array([[0.38, 0.82, 0.66, 0.04, 0.55, 0.05, 0.12, (125.0 - 50.0)/150.0]])\n",
    "\n",
    "distances, indices = knn_cosine.kneighbors(sample_query, n_neighbors=5)\n",
    "\n",
    "print(\"=== Top 5 Recommendations (Cosine Distance) ===\")\n",
    "for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):\n",
    "    track = df.iloc[idx]\n",
    "    sim = (1.0 - dist) * 100\n",
    "    print(f\"{rank}. {track['title']} - {track['artist']} [{track['genre']}] | Match: {sim:.1f}% | Distance: {dist:.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 6. Integrating Generative AI (LLM) for Prompt Parsing & Narrative\n",
    "The Generative AI layer translates natural language thoughts into the continuous 8D acoustic space and crafts poetic narratives."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "sys.path.append('../backend')\n",
    "from llm_engine import llm_engine\n",
    "\n",
    "prompt = \"Sitting in a rainy cafe with warm coffee, watching raindrops slide down the glass window, feeling contemplative and peaceful\"\n",
    "parsed_mood = llm_engine.analyze_mood_prompt(prompt)\n",
    "print(\"LLM Semantic Decomposition:\")\n",
    "print(json.dumps(parsed_mood, indent=2))"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbformat": 4,
   "nbformat_minor": 2
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
notebook_path = os.path.join(base_dir, "notebook", "Mood_Music_KNN_Model.ipynb")
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook_content, f, indent=2)

print(f"Jupyter Notebook successfully written to {notebook_path}")
