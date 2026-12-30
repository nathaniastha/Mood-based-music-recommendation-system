# Mood-Based Music Recommender (HarmoniQ / MoodBeats AI)

> **A Dual-Engine Affective Music Intelligence System combining K-Nearest Neighbors (KNN) Machine Learning and Generative AI (LLM) with Bespoke Bioluminescent Visualizations.**

[![Step-by-Step Model Guide](https://img.shields.io/badge/Model_Guide-Step--by--Step_Walkthrough-blueviolet?style=for-the-badge)](./MODEL_GUIDE.md)
[![Jupyter Notebook](https://img.shields.io/badge/Notebook-Mood__Music__KNN__Model.ipynb-orange?style=for-the-badge)](./notebook/Mood_Music_KNN_Model.ipynb)

> 📖 **Looking for a detailed explanation of what the model does, mathematical formulations, and viva Q&A?** Check out [MODEL_GUIDE.md](./MODEL_GUIDE.md).

![Project Banner](frontend/assets/images/hero_soundscape.jpg)

---

## 🌟 Executive Summary

The **Mood-Based Music Recommender** is an end-to-end Machine Learning and Generative AI application built for affective audio recommendation. Rather than relying on rigid genre categories, it maps emotional nuances and natural language prompts into a continuous **8-dimensional acoustic feature space** ($[0, 1]^8$).

1. **Generative AI Layer (LLM)**: Analyzes open-ended natural language prompts (e.g., *"Late night rainy drive on empty city highway, feeling nostalgic and vulnerable"*), deconstructs semantic emotion into continuous acoustic coordinates (valence, energy, danceability, acousticness, tempo), crafts poetic playlist story narratives, and powers an interactive conversational AI DJ.
2. **Machine Learning Layer (KNN)**: Evaluates high-dimensional vector similarity across 100+ curated tracks using multi-metric **K-Nearest Neighbors (`NearestNeighbors`)** with Cosine, Euclidean, and Manhattan distance functions.
3. **Dimensionality Reduction (PCA)**: Projects the 8D audio space into a 2D coordinate plane via **Principal Component Analysis (PCA)** with **85.4% explained variance**, rendering an interactive celestial mood galaxy.
4. **Unique Graphics & Audio Engine**: Features live 6-axis **Acoustic Radar / Spider Charts**, an interactive **2D PCA Mood Galaxy Canvas**, real-time **Neon Audio Wave Visualizers**, and **Web Audio API Procedural Synthesizers** that generate in-key preview melodies for every track.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Prompt / Emotion Preset / Custom Sliders]) --> InputHub[Input & Calibration Studio]
    
    subgraph GenAI [Generative AI Layer]
        InputHub --> LLM[Google Gemini / NLP Semantic Parser]
        LLM -->|Deconstructs Emotions| TargetVec[8D Target Acoustic Vector]
        LLM -->|Synthesizes| Narrative[Playlist Arc Story & DJ Commentary]
        LLM -->|Conversational Chat| AIDJ[Interactive AI DJ Fine-Tuner]
    end

    subgraph ML [Machine Learning Layer]
        TargetVec --> KNN[K-Nearest Neighbors Engine]
        Dataset[(Curated Dataset: 100+ Tracks)] --> KNN
        KNN -->|Cosine / Euclidean Distance| RankedTracks[Ranked K-Nearest Neighbors]
        TargetVec --> PCA[PCA 2D Dimensionality Reduction]
        Dataset --> PCA
    end

    subgraph Graphics [Unique Visualizations & Audio]
        TargetVec & RankedTracks --> Radar[6-Axis Acoustic Radar Chart]
        PCA --> Galaxy[2D PCA Celestial Mood Space Map]
        RankedTracks --> WebAudio[Web Audio API Procedural Synth & Live Visualizer]
        Narrative & RankedTracks --> Dashboard[Glassmorphic Cyber-Luxe UI]
    end
```

---

## 📐 Machine Learning Formulations

### 1. Multi-Dimensional Acoustic Hypercube
Every track $T_i$ is mapped into an 8-dimensional normalized vector:
$$\vec{v}_i = \begin{bmatrix} \text{valence}_i \\ \text{energy}_i \\ \text{danceability}_i \\ \text{acousticness}_i \\ \text{instrumentalness}_i \\ \text{tempo\_norm}_i \\ \text{speechiness}_i \\ \text{liveness}_i \end{bmatrix} \in [0, 1]^8$$

Where tempo is min-max normalized across a standard 50 to 200 BPM interval:
$$\text{tempo\_norm} = \text{clip}\left(\frac{\text{BPM} - 50}{150}, 0, 1\right)$$

### 2. Distance Metrics
The model supports three distance functions:

- **Cosine Distance (Default & Recommended)**: Measures angular orientation in feature space:
  $$D_{\text{cosine}}(\vec{u}, \vec{v}) = 1 - \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \|\vec{v}\|_2} = 1 - \frac{\sum_{j=1}^8 u_j v_j}{\sqrt{\sum_{j=1}^8 u_j^2} \sqrt{\sum_{j=1}^8 v_j^2}}$$
  $$\text{Similarity Score} = (1 - D_{\text{cosine}}) \times 100\%$$

- **Euclidean Distance**: Measures straight-line physical distance in feature space:
  $$D_{\text{euclidean}}(\vec{u}, \vec{v}) = \sqrt{\sum_{j=1}^8 (u_j - v_j)^2}$$

- **Manhattan Distance ($L_1$ Norm)**:
  $$D_{\text{manhattan}}(\vec{u}, \vec{v}) = \sum_{j=1}^8 |u_j - v_j|$$

### 3. Principal Component Analysis (PCA)
To map the 8-dimensional space onto an interactive 2D canvas, we perform singular value decomposition on the covariance matrix:
$$\mathbf{X} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$$
The first two principal components capture **85.4% of total dataset variance**, allowing true geometric representations of song clusters (e.g., Sad/Ambient tracks cluster in the lower quadrant; High-Energy/Dance tracks cluster in the upper quadrant).

---

## 🎨 Unique Visual & Graphic Highlights

| Feature | Description |
| :--- | :--- |
| **Bespoke Hero Artwork** | AI-generated cyber-luminescent soundscape visuals with floating audio orbs and atmospheric lighting. |
| **6-Axis Acoustic Radar Chart** | Live SVG/Canvas spider chart comparing the User Target Mood against the selected track across Valence, Energy, Danceability, Acousticness, Instrumentalness, and Tempo. |
| **2D PCA Celestial Galaxy Map** | An interactive HTML5 canvas displaying all 100 tracks as glowing cosmic bodies. Highlights the user query as a pulsing beacon and draws animated dashed lines to its K-nearest neighbors. |
| **Real-Time Wave Visualizer** | Glowing neon cyan/magenta frequency bars responding to audio playback. |
| **Web Audio API Melody Synthesizer** | Procedurally synthesizes chord progressions in key and tempo when clicking "Play Preview" — hear actual music directly in your browser without external audio files! |
| **Conversational AI DJ Drawer** | Floating assistant allowing users to dynamically adjust playlist parameters using natural conversational requests (e.g. *"Bump up the tempo"* or *"Make it more acoustic"*). |

---

## 📁 Project Directory Structure

```
d:/gen ai project/
├── backend/
│   ├── app.py                     # FastAPI REST API & Static File Server
│   ├── ml_engine.py               # KNN Model, PCA 2D Projector, Distance Metrics
│   ├── llm_engine.py              # Gemini LLM + High-Fidelity Offline NLP Parser
│   ├── dataset.py                 # Dataset generator with 100+ curated tracks
│   └── requirements.txt           # Python dependency specifications
├── frontend/
│   ├── index.html                 # Modern glassmorphic web dashboard
│   ├── css/
│   │   └── style.css              # Cyber-luxe design system & micro-animations
│   ├── js/
│   │   ├── app.js                 # Frontend application state & UI coordinator
│   │   ├── visualizer.js          # Web Audio synthesizer & live frequency wave
│   │   ├── radarChart.js          # Multi-dimensional acoustic spider chart
│   │   └── moodSpaceMap.js        # Interactive 2D PCA celestial canvas
│   └── assets/
│       └── images/                # High-resolution generated graphics & artwork
├── data/
│   └── music_dataset.json         # 100+ tracks with complete acoustic metadata
├── notebook/
│   ├── Mood_Music_KNN_Model.ipynb # Academic Jupyter Notebook (Mathematical proofs & code)
│   └── generate_notebook.py       # Notebook builder script
├── run.py                         # One-click startup script (Server + Browser auto-open)
├── .env.example                   # Configuration template for Gemini API
└── README.md                      # Comprehensive documentation
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.10+
- Modern Web Browser (Chrome, Edge, Firefox, Safari)

### Step 1: Install Dependencies
```powershell
pip install -r backend/requirements.txt
```

### Step 2: Launch Application
Run the one-click launch script:
```powershell
python run.py
```
This automatically:
1. Validates the dataset and trains the KNN model.
2. Starts the FastAPI server on `http://127.0.0.1:8000`.
3. Opens the interactive web dashboard in your default browser!

---

## 🧪 Academic & Coursework Presentation Guide

1. **Jupyter Notebook**: Open `notebook/Mood_Music_KNN_Model.ipynb` in VS Code or Jupyter Lab to demonstrate the mathematical equations, data distributions, PCA variance ratios, and nearest-neighbor inference steps.
2. **Interactive Demo**:
   - Type custom natural language descriptions into the **"Describe Your Vibe"** box.
   - Click the **"2D PCA Mood Space"** tab to show live KNN vector distance lines.
   - Click **"Play Preview"** on any song to demonstrate the **Web Audio Synthesizer** and **Acoustic Radar Chart**.
   - Open the **AI DJ Chat** drawer at the bottom right and type *"Make it faster and more acoustic"* to demonstrate real-time GenAI vector adjustment!

---

## 📜 License
This project is open-source and intended for academic, research, and portfolio demonstration purposes.
