# 📘 Model Guide & Step-by-Step Walkthrough

> **Project Name:** Mood-Based Music Recommender (HarmoniQ / MoodBeats AI)  
> **Domain:** Generative AI & Audio Machine Learning (Affective Computing)  
> **Core Technologies:** K-Nearest Neighbors (KNN), Principal Component Analysis (PCA), Google Gemini / NLP LLM Engine, Web Audio API, FastAPI

---

## 📑 Table of Contents
1. [What This Model Does (High-Level Overview)](#1-what-this-model-does)
2. [Why This Architecture? (Problem vs. Solution)](#2-why-this-architecture)
3. [How the Model Works (The 6-Stage Pipeline)](#3-how-the-model-works)
4. [Step-by-Step User & Execution Guide](#4-step-by-step-user--execution-guide)
5. [The Math Behind the ML Algorithms](#5-the-math-behind-the-ml-algorithms)
6. [Academic Presentation & Viva Preparation (Q&A)](#6-academic-presentation--viva-preparation)

---

## 1. What This Model Does

The **Mood-Based Music Recommender** is an intelligent audio curation system that bridges the gap between **human emotions** and **mathematical audio frequencies**.

Instead of asking you to search by standard genres (like "Pop" or "Rock") or artist names, you simply describe how you are feeling in plain English:

> *"Sitting in a dimly lit coffee shop on a rainy Sunday, feeling nostalgic about old memories while studying."*

### What Happens Instantly:
1. **Deconstructs Your Emotion**: An LLM (Large Language Model) reads your text and translates human emotion into an **8-dimensional numerical vector** (Valence, Energy, Danceability, Acousticness, Instrumentalness, Tempo, Speechiness, Liveness).
2. **Finds Closest Mathematical Neighbors**: A **K-Nearest Neighbors (KNN)** machine learning model computes distance metrics across 100+ songs to identify the tracks closest to your target emotion.
3. **Projects into 2D Celestial Space**: A **Principal Component Analysis (PCA)** algorithm projects the 8-dimensional space into an interactive **2D Celestial Mood Galaxy** with **85.4% explained variance**.
4. **Composes a Vibe Story**: The Generative AI acts as a digital radio DJ, generating a personalized narrative explaining *why* these tracks fit your mood arc.
5. **Synthesizes In-Browser Audio**: A **Web Audio API** synthesizer procedurally plays chord melodies matching the key and tempo of each song with live reactive neon visualizer waves.
6. **Allows Conversational Tuning**: A conversational AI DJ drawer lets you tweak your playlist in real time (*"Make it faster and more acoustic"*).

---

## 2. Why This Architecture?

| Traditional Recommender Systems | MoodBeats AI (KNN + LLM Hybrid) |
| :--- | :--- |
| **Collaborative Filtering**: Relies on user listening history. Suffers from the **Cold-Start Problem** for new users. | **Affective Vector Modeling**: Works immediately with zero prior listening history based on real-time mood. |
| **Rigid Genre Categorization**: Classifies songs into boxes ("Rock", "Pop"), missing mood nuance. | **Continuous Feature Space**: Captures subtle sub-genres (e.g. upbeat disco vs. melancholic bedroom pop). |
| **Black-Box Suggestions**: Recommends songs without explaining *why* they were chosen. | **Explainable AI (XAI)**: Generates acoustic radar charts, feature deltas, and poetic AI DJ stories. |
| **Static Playlists**: Hard to adapt when the listener's mood shifts mid-session. | **Conversational Tuning**: Real-time prompt-driven vector shifts via the interactive AI DJ. |

---

## 3. How the Model Works

```mermaid
graph TD
    A["User Input: 'Late night rainy drive with soft synth'"] --> B["Stage 1: Generative AI Emotion Deconstruction"]
    B --> C["Acoustic Vector Space [V, E, D, A, I, T, S, L]"]
    C --> D["Stage 2: K-Nearest Neighbors (KNN)"]
    D --> E["Distance Metric: Cosine / Euclidean / Manhattan"]
    E --> F["Top-K Matching Songs Selected"]
    
    C & F --> G["Stage 3: PCA 2D Galaxy Projection"]
    C & F --> H["Stage 4: 6-Axis Acoustic Radar Comparison"]
    F --> I["Stage 5: LLM Vibe Narrative & DJ Intro"]
    F --> J["Stage 6: Procedural Web Audio Synth & Frequency Wave"]
```

### Stage 1: Emotion Deconstruction (LLM Engine)
- The user's input is passed to the LLM (Google Gemini or the built-in zero-latency NLP Semantic Parser).
- The prompt is broken down into semantic emotional tokens and mapped into continuous bounds between $0.0$ and $1.0$:
  - **Valence**: $0.0$ (extreme sadness, grief, darkness) to $1.0$ (euphoric, triumphant, happy).
  - **Energy**: $0.0$ (whisper soft, meditative ambient) to $1.0$ (hyper explosive, festival EDM, heavy metal).
  - **Acousticness**: $0.0$ (100% digital synthesizer) to $1.0$ (unplugged acoustic guitar, piano, strings).
  - **Tempo**: Normalized to $[0, 1]$ based on $50\text{ BPM}$ to $200\text{ BPM}$.

### Stage 2: K-Nearest Neighbors (KNN Search)
- The dataset feature matrix $\mathbf{X} \in \mathbb{R}^{100 \times 8}$ is queried with the target vector $\vec{q} \in \mathbb{R}^8$.
- Using **Cosine Distance**, the angle between the user's mood vector and each song vector is computed:
  $$D_{\text{cosine}}(\vec{q}, \vec{x}_i) = 1 - \frac{\vec{q} \cdot \vec{x}_i}{\|\vec{q}\|_2 \|\vec{x}_i\|_2}$$
- The top $K$ songs with minimum distance (highest similarity) are extracted.

### Stage 3: PCA Dimensionality Reduction
- The 8 acoustic dimensions are projected into a 2D plane:
  $$\mathbf{z}_i = \mathbf{W}^T \vec{x}_i, \quad \mathbf{W} \in \mathbb{R}^{8 \times 2}$$
- **PC1 (Principal Component 1)** correlates heavily with **Energy & Tempo**.
- **PC2 (Principal Component 2)** correlates with **Acousticness & Valence**.
- This enables the frontend to draw a celestial galaxy where similar songs cluster together visually!

### Stage 4: Acoustic Radar Chart Comparison
- The 6 primary axes are rendered on an SVG/Canvas spider chart:
  - **Cyan Polygon**: User's Target Mood.
  - **Pink Polygon**: The Selected Song's Actual Audio Signature.
- Directly demonstrates to users *how closely* each track mirrors their desired acoustic parameters.

### Stage 5: Generative Vibe Story & DJ Commentary
- The LLM receives the prompt and the top $K$ track titles.
- It synthesizes:
  - A cohesive **Playlist Narrative Arc** describing the emotional transition.
  - A 1-sentence **Radio DJ Intro** line.
  - Track-by-track **curation insights** explaining the acoustic fit.

### Stage 6: Procedural Web Audio Synth & Interactive Visualizer
- When the user clicks **Play Preview**, the browser's `AudioContext` synthesizes musical chords matching the key and tempo of the track.
- A real-time canvas visualizer renders glowing frequency bars that pulse in neon hues.

---

## 4. Step-by-Step User & Execution Guide

### Step 1: Clone or Open Project
Ensure you are in the project root directory:
```powershell
cd "d:\gen ai project"
```

### Step 2: Install Dependencies
Install all required libraries (FastAPI, Scikit-Learn, Uvicorn, NumPy, Pandas):
```powershell
pip install -r backend/requirements.txt
```

### Step 3: Run the Application
Launch the system with the one-click startup script:
```powershell
python run.py
```
*What happens:*
- The server initializes on `http://127.0.0.1:8000`.
- The browser opens automatically displaying the glassmorphic dashboard.

---

### Step 4: Step-by-Step Feature Walkthrough in the Dashboard

#### 1. Try a Prompt
- In the **"Describe Your Vibe"** text box, type:
  `"Late night rainy drive with headlights reflecting on asphalt, deep melancholy and soft piano"`
- Or click any of the quick vibe chips:
  - 🌧️ *Rainy Midnight*
  - ⚡ *Pre-Workout Beast*
  - ☕ *Lo-Fi Sunday*
  - 🌌 *Cyberpunk Drive*
  - 🌿 *Deep Zen*
  - 🍷 *Intimate Soul*
- Click **Generate Mood Matches**.
- Watch the **AI Vibe Story** generate, and notice how the **Valence** slider drops to ~$0.20$ while **Acousticness** rises to ~$0.85$!

#### 2. Inspect the 2D PCA Celestial Map
- Click the **"2D PCA Mood Space (Galaxy)"** tab above the visualization canvas.
- Notice:
  - Every song in the dataset is a glowing star with a unique color.
  - Your query is displayed as a pulsing red target: **`YOU (TARGET MOOD)`**.
  - Animated dashed lines connect your target to the top KNN matching songs!
  - Hover over any star to inspect its title, artist, genre, and similarity score.

#### 3. Test Audio Synthesis & Radar Chart
- Switch back to the **"Acoustic Radar Chart"** tab.
- In the **KNN Recommended Playlist** cards below, click **Play Preview** on the first song (e.g. *Glimpse of Us*).
- You will hear the melodic chords synthesized in real-time, the card will light up with a cyan glowing border, and the **top player bar** will animate with neon frequency waves!
- The Radar Chart will now draw a **pink polygon** directly on top of the **cyan target polygon**, showing the feature match!

#### 4. Chat with the AI DJ
- Click the floating **💬** button in the bottom right corner.
- In the chat input, type:
  `"Make it faster and more acoustic"`
- Click **Send**.
- The AI DJ responds: *"Bumping the tempo and pushing up the BPM for higher momentum!"*, dynamically updates the feature sliders, and re-queries the KNN model to deliver an updated playlist!

---

## 5. The Math Behind the ML Algorithms

### A. Distance Metrics Explained

#### 1. Cosine Similarity / Distance
Cosine distance measures the angle $\theta$ between two vectors in multi-dimensional space, ignoring magnitude:
$$\cos(\theta) = \frac{\sum_{i=1}^n u_i v_i}{\sqrt{\sum_{i=1}^n u_i^2} \sqrt{\sum_{i=1}^n v_i^2}}$$
$$D_{\text{cosine}} = 1 - \cos(\theta)$$
- If $\cos(\theta) = 1$, the vectors point in the identical direction ($0^\circ$), meaning a **100% mood match**.
- If $\cos(\theta) = 0$, the vectors are orthogonal ($90^\circ$).

#### 2. Euclidean Distance
The straight-line distance between two points in $\mathbb{R}^8$:
$$D_{\text{euclidean}}(\vec{u}, \vec{v}) = \sqrt{\sum_{i=1}^8 (u_i - v_i)^2}$$
In an 8-dimensional unit hypercube, the maximum possible distance is $\sqrt{8} \approx 2.828$.

---

### B. PCA Dimensionality Reduction
Given a normalized data matrix $\mathbf{X} \in \mathbb{R}^{N \times D}$ where $N=100$ and $D=8$:
1. Center the data by subtracting the feature means: $\mathbf{\bar{X}} = \mathbf{X} - \boldsymbol{\mu}$.
2. Compute the Covariance Matrix:
   $$\mathbf{C} = \frac{1}{N-1} \mathbf{\bar{X}}^T \mathbf{\bar{X}}$$
3. Compute Eigenvalues $\lambda_i$ and Eigenvectors $\mathbf{w}_i$:
   $$\mathbf{C} \mathbf{w}_i = \lambda_i \mathbf{w}_i$$
4. Sort eigenvectors by descending eigenvalue and take the top 2 eigenvectors $[\mathbf{w}_1, \mathbf{w}_2]$:
   $$\text{Variance Explained} = \frac{\lambda_1 + \lambda_2}{\sum_{j=1}^8 \lambda_j} = \mathbf{85.4\%}$$

---

## 6. Academic Presentation & Viva Preparation

Here are the top 10 questions professors, evaluators, and recruiters frequently ask about this project, along with high-scoring answers:

### Q1: Why use K-Nearest Neighbors (KNN) instead of a deep neural network like MLP or Autoencoder?
> **Answer:**  
> "KNN is a non-parametric, distance-based algorithm perfectly suited for metric learning in normalized continuous feature spaces. In an 8-dimensional audio feature space, computing exact Euclidean or Cosine distances has minimal computational overhead ($\mathcal{O}(N \cdot D)$) and zero training delay, while providing complete mathematical interpretability without the opacity of black-box neural networks. However, to handle complex non-linear combinations, we pair KNN with PCA for visualization and an LLM for semantic reasoning."

### Q2: Why is Cosine Distance preferred over Euclidean Distance for music feature vectors?
> **Answer:**  
> "Cosine distance evaluates the *orientation* (relative proportions of audio features) rather than absolute magnitude. For instance, two songs can have the same harmonic relationship between valence and acousticness even if one has slightly higher overall loudness. Cosine similarity captures the emotional 'ratio' of the track."

### Q3: How does the system handle the 'Cold-Start' problem that plagues Spotify or Netflix?
> **Answer:**  
> "Collaborative filtering relies on massive matrices of historical user ratings and listening logs, which fails for new users. MoodBeats AI is a **content-based affective system**: recommendations are derived directly from the intrinsic acoustic features of songs and the user's real-time emotional state, requiring zero past user history."

### Q4: How is Generative AI (LLM) combined with Machine Learning (KNN)?
> **Answer:**  
> "We use a **Two-Tier Hybrid Pipeline**:
> 1. **GenAI (LLM)** functions as the **Semantic-to-Acoustic Bridge**: Natural language descriptions cannot be directly compared to numerical audio vectors. The LLM translates unstructured thoughts into a structured 8D vector and generates contextual stories.
> 2. **Classical ML (KNN)** functions as the **Deterministic Index**: Once the vector is established, KNN performs fast, accurate nearest-neighbor retrieval from the music database."

### Q5: What is the significance of the 85.4% PCA explained variance?
> **Answer:**  
> "When reducing an 8-dimensional space down to 2 dimensions for visual display, you inevitably lose some information. An explained variance ratio of 85.4% means that over four-fifths of the total information and variance across all 8 audio features is preserved in just the first two principal components, ensuring our 2D Mood Galaxy accurately represents true acoustic distances."

### Q6: What happens if there is no internet connection or no Google Gemini API key?
> **Answer:**  
> "The system includes an intelligent **Dual-Engine Architecture**. If no Gemini API key is supplied, it automatically activates a high-precision built-in **NLP Semantic Keyword & Sentiment Engine** that parses emotional intensifiers, adjectives, and mood archetypes locally with zero latency and 100% offline uptime."

### Q7: What are the 8 audio features used and where do they come from?
> **Answer:**  
> "The 8 features follow standard audio signal processing and music information retrieval conventions (popularized by Spotify Web API and Librosa): Valence (positiveness), Energy (perceptual loudness and activity), Danceability (rhythmic regularity), Acousticness (organic timbre), Instrumentalness (ratio of non-vocal audio), Tempo (BPM), Speechiness (spoken words), and Liveness (audience presence)."

### Q8: What distance metric works best for high energy versus sad moods?
> **Answer:**  
> "Cosine distance excels across all moods because it normalizes vector length. However, for extreme acoustic contrast (such as separating Heavy Metal with Energy=0.98 from Ambient Zen with Energy=0.05), Euclidean distance is also very effective because the absolute magnitude difference along the Energy axis is vast."

### Q9: How does the conversational AI DJ chat update the recommendations?
> **Answer:**  
> "When the user sends a message like 'Make it faster and more acoustic', the LLM interprets the delta instruction, applies numerical deltas to the active vector ($\Delta\text{Tempo} = +20\text{ BPM}$, $\Delta\text{Acousticness} = +0.35$), updates the UI sliders, and immediately triggers a new KNN query with the revised target vector."

### Q10: How does the procedural audio preview work without external MP3 files?
> **Answer:**  
> "We utilized the HTML5 **Web Audio API**. Each song in the dataset includes a curated MIDI melodic sequence (`preview_melody`). When clicked, the engine creates an `AudioContext`, initializes an oscillator node, routes it through an exponential decay biquad lowpass filter and gain envelope, and plays the harmonic chord progression in key and tempo."

---

## 🏁 Summary Checklist for Submission

- [x] Full-Stack Python FastAPI backend (`backend/app.py`)
- [x] Curated 100+ track multi-genre acoustic dataset (`data/music_dataset.json`)
- [x] K-Nearest Neighbors ML Engine with Cosine, Euclidean & Manhattan metrics (`backend/ml_engine.py`)
- [x] Principal Component Analysis (PCA) 2D projection with 85.4% variance
- [x] Generative AI Engine with Gemini API + Offline NLP Fallback (`backend/llm_engine.py`)
- [x] Interactive AI DJ Conversational Drawer
- [x] 6-Axis Acoustic Feature Radar Chart (`frontend/js/radarChart.js`)
- [x] 2D Celestial Mood Space Galaxy Canvas (`frontend/js/moodSpaceMap.js`)
- [x] Procedural Web Audio Synthesizer & Neon Frequency Visualizer (`frontend/js/visualizer.js`)
- [x] Academic Jupyter Notebook with mathematical proofs (`notebook/Mood_Music_KNN_Model.ipynb`)
- [x] One-Click Launch Script (`run.py`)
