"""
Generative AI (LLM) Engine for Mood-Based Music Recommender
Supports:
1. Google Gemini Generative AI (gemini-1.5-flash / gemini-2.5-flash)
2. Intelligent NLP Offline Semantic Parser (zero-key fallback)
3. Prompt-to-Acoustic-Vector Deconstruction
4. Dynamic Vibe Story & Recommendation Narrative Generation
5. Conversational AI Music DJ for real-time playlist refinement
"""

import os
import json
import re
from typing import Dict, Any, List

# Try importing google.generativeai
try:
    import google.generativeai as genai
    HAS_GEMINI_PKG = True
except ImportError:
    HAS_GEMINI_PKG = False

# Emotional lexicon for offline semantic deconstruction
EMOTION_KEYWORDS = {
    "euphoric": {
        "words": ["happy", "ecstatic", "joy", "celebrate", "party", "dance", "excited", "fun", "summer", "sunny", "bounce", "festival", "club", "groovy", "upbeat", "vibrant", "smile", "cheer"],
        "vector": {"valence": 0.90, "energy": 0.85, "danceability": 0.82, "acousticness": 0.08, "instrumentalness": 0.10, "tempo": 126.0}
    },
    "melancholic": {
        "words": ["sad", "heartbroken", "crying", "tears", "lonely", "alone", "miss", "grief", "nostalgia", "nostalgic", "regret", "depressed", "blue", "rain", "gloomy", "loss", "pain", "somber"],
        "vector": {"valence": 0.16, "energy": 0.25, "danceability": 0.40, "acousticness": 0.85, "instrumentalness": 0.05, "tempo": 76.0}
    },
    "zen": {
        "words": ["calm", "peace", "peaceful", "relax", "meditate", "meditation", "sleep", "soothing", "quiet", "zen", "nature", "breathing", "rest", "tranquil", "serene", "ambient", "healing", "spa"],
        "vector": {"valence": 0.30, "energy": 0.10, "danceability": 0.20, "acousticness": 0.95, "instrumentalness": 0.92, "tempo": 60.0}
    },
    "chill": {
        "words": ["chill", "lofi", "lo-fi", "study", "studying", "focus", "work", "coffee", "cozy", "blanket", "tea", "coding", "read", "reading", "mellow", "smooth", "sunday", "afternoon"],
        "vector": {"valence": 0.62, "energy": 0.42, "danceability": 0.72, "acousticness": 0.68, "instrumentalness": 0.70, "tempo": 85.0}
    },
    "cyberpunk": {
        "words": ["night", "drive", "driving", "neon", "cyberpunk", "synth", "synthwave", "retro", "highway", "midnight", "tokyo", "futuristic", "darkwave", "blade runner", "city lights", "speed"],
        "vector": {"valence": 0.40, "energy": 0.80, "danceability": 0.68, "acousticness": 0.04, "instrumentalness": 0.55, "tempo": 125.0}
    },
    "workout": {
        "words": ["gym", "workout", "lift", "lifting", "run", "running", "cardio", "pump", "power", "aggressive", "rage", "hardcore", "heavy", "fire", "intense", "beast", "grind", "push"],
        "vector": {"valence": 0.50, "energy": 0.96, "danceability": 0.78, "acousticness": 0.01, "instrumentalness": 0.10, "tempo": 140.0}
    },
    "romantic": {
        "words": ["love", "crush", "date", "romantic", "intimate", "candlelight", "kiss", "holding hands", "sweet", "sensual", "soul", "warmth", "flirt", "heart", "darling", "honey"],
        "vector": {"valence": 0.68, "energy": 0.42, "danceability": 0.70, "acousticness": 0.52, "instrumentalness": 0.02, "tempo": 90.0}
    },
    "dark_academia": {
        "words": ["classical", "piano", "violin", "orchestra", "library", "books", "history", "vintage", "poetry", "philosophical", "mystery", "museum", "foggy", "gothic", "academic", "deep"],
        "vector": {"valence": 0.22, "energy": 0.35, "danceability": 0.32, "acousticness": 0.92, "instrumentalness": 0.88, "tempo": 92.0}
    }
}

class LLMEngine:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.client = None
        self._init_gemini()

    def update_api_key(self, api_key: str):
        self.api_key = api_key
        self._init_gemini()

    def _init_gemini(self):
        if HAS_GEMINI_PKG and self.api_key and len(self.api_key.strip()) > 10:
            try:
                genai.configure(api_key=self.api_key.strip())
                self.client = genai.GenerativeModel("gemini-1.5-flash")
                print("[LLM Engine] Google Gemini AI Model initialized successfully.")
            except Exception as e:
                print(f"[LLM Engine] Gemini init warning: {e}. Falling back to NLP engine.")
                self.client = None
        else:
            self.client = None

    def is_gemini_active(self) -> bool:
        return self.client is not None

    def analyze_mood_prompt(self, user_prompt: str) -> Dict[str, Any]:
        """
        Deconstructs user prompt into acoustic coordinates and emotional nuances.
        Uses Gemini if configured, otherwise high-precision NLP semantic analyzer.
        """
        if self.is_gemini_active():
            try:
                return self._analyze_with_gemini(user_prompt)
            except Exception as e:
                print(f"[LLM Engine] Gemini API call error: {e}. Falling back to offline NLP.")

        return self._analyze_with_nlp(user_prompt)

    def _analyze_with_gemini(self, prompt: str) -> Dict[str, Any]:
        system_instruction = """
You are an expert Audio Musicologist and Emotion AI.
Your job is to analyze the user's emotional description or aesthetic vibe, and map it into continuous acoustic audio feature space between 0.0 and 1.0.

Output MUST be valid JSON only with keys:
{
  "valence": float (0.0 to 1.0, musical positivity/happiness),
  "energy": float (0.0 to 1.0, intensity and activity),
  "danceability": float (0.0 to 1.0, rhythmic ease),
  "acousticness": float (0.0 to 1.0, acoustic/unplugged feel),
  "instrumentalness": float (0.0 to 1.0, absence of vocal lyrics),
  "tempo": float (50.0 to 180.0 BPM),
  "mood_title": string (3-5 words evocative title, e.g. "Midnight Rain Reflections"),
  "detected_mood_category": string ("Euphoric", "Melancholic", "Zen", "Chill / Lo-Fi", "Cyberpunk", "Workout", "Romantic", "Dark Academia"),
  "emotion_tags": [list of 3-4 emotional keywords],
  "reasoning": string (1-2 sentences on how the emotion maps to these audio frequencies)
}
Do NOT include markdown backticks or extra text, just raw JSON.
"""
        response = self.client.generate_content([system_instruction, f"User Input: {prompt}"])
        text = response.text.strip()
        # Clean json
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        parsed = json.loads(text)
        return parsed

    def _analyze_with_nlp(self, prompt: str) -> Dict[str, Any]:
        """Sophisticated NLP semantic keyword & sentiment analyzer"""
        prompt_lower = prompt.lower()
        words = re.findall(r'\b[a-z]{3,}\b', prompt_lower)

        # Match counts against emotion keyword clusters
        scores = {}
        for mood, data in EMOTION_KEYWORDS.items():
            match_count = sum(1 for w in words if w in data["words"])
            # Substring match bonus
            for kw in data["words"]:
                if kw in prompt_lower and kw not in words:
                    match_count += 0.5
            scores[mood] = match_count

        best_mood = max(scores, key=scores.get)
        top_score = scores[best_mood]

        # Default to chill/contemplative if completely ambiguous
        if top_score == 0:
            best_mood = "chill"

        base_vec = dict(EMOTION_KEYWORDS[best_mood]["vector"])

        # Fine-tune based on contextual intensifiers
        if any(w in prompt_lower for w in ["heavy", "very", "extreme", "maximum", "insane", "fast"]):
            base_vec["energy"] = min(1.0, base_vec["energy"] + 0.15)
            base_vec["tempo"] = min(175.0, base_vec["tempo"] + 15.0)
        if any(w in prompt_lower for w in ["slow", "soft", "whisper", "delicate", "quiet"]):
            base_vec["energy"] = max(0.05, base_vec["energy"] - 0.15)
            base_vec["tempo"] = max(55.0, base_vec["tempo"] - 15.0)
            base_vec["acousticness"] = min(0.98, base_vec["acousticness"] + 0.15)
        if any(w in prompt_lower for w in ["acoustic", "guitar", "piano", "unplugged"]):
            base_vec["acousticness"] = 0.90
        if any(w in prompt_lower for w in ["synthesizer", "electronic", "bass", "beat", "edm"]):
            base_vec["acousticness"] = max(0.02, base_vec["acousticness"] - 0.3)
        if any(w in prompt_lower for w in ["instrumental", "no lyrics", "bgm", "ambient"]):
            base_vec["instrumentalness"] = 0.88

        # Titles and emotional tags
        titles_map = {
            "euphoric": "Solar Bloom & Electric Euphoria",
            "melancholic": "Midnight Rain & Reverie",
            "zen": "Tranquil Waters & Solitude",
            "chill": "Sunday Lo-Fi Warmth",
            "cyberpunk": "Neon Highway Horizon",
            "workout": "Adrenaline Kinetic Surge",
            "romantic": "Velvet Sunset Harmony",
            "dark_academia": "Nocturnal Library Cadence"
        }

        category_labels = {
            "euphoric": "Euphoric",
            "melancholic": "Melancholic",
            "zen": "Zen",
            "chill": "Chill / Lo-Fi",
            "cyberpunk": "Cyberpunk",
            "workout": "Workout",
            "romantic": "Romantic",
            "dark_academia": "Dark Academia"
        }

        tags_map = {
            "euphoric": ["vibrant", "uplifting", "radiant", "liberating"],
            "melancholic": ["wistful", "somber", "introspective", "cathartic"],
            "zen": ["meditative", "peaceful", "stillness", "healing"],
            "chill": ["mellow", "unhurried", "contemplative", "warm"],
            "cyberpunk": ["nocturnal", "analog", "electric", "cinematic"],
            "workout": ["kinetic", "hyped", "relentless", "powerful"],
            "romantic": ["intimate", "tender", "sweet", "sensual"],
            "dark_academia": ["brooding", "scholarly", "poetic", "classical"]
        }

        return {
            "valence": round(base_vec["valence"], 2),
            "energy": round(base_vec["energy"], 2),
            "danceability": round(base_vec["danceability"], 2),
            "acousticness": round(base_vec["acousticness"], 2),
            "instrumentalness": round(base_vec["instrumentalness"], 2),
            "tempo": round(base_vec["tempo"], 1),
            "mood_title": titles_map.get(best_mood, "Harmonic Frequency"),
            "detected_mood_category": category_labels.get(best_mood, "Chill / Lo-Fi"),
            "emotion_tags": tags_map.get(best_mood, ["balanced", "harmonic", "expressive"]),
            "reasoning": f"Derived from emotional sentiment analysis reflecting {best_mood} acoustic dynamics with energy={base_vec['energy']} and valence={base_vec['valence']}."
        }

    def generate_vibe_narrative(self, user_prompt: str, mood_data: Dict[str, Any], recommended_tracks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generates an AI DJ narrative and track-by-track curation commentary.
        """
        if self.is_gemini_active():
            try:
                return self._generate_narrative_with_gemini(user_prompt, mood_data, recommended_tracks)
            except Exception as e:
                print(f"[LLM Engine] Gemini narrative generation error: {e}. Falling back to offline narrative.")

        return self._generate_narrative_offline(user_prompt, mood_data, recommended_tracks)

    def _generate_narrative_with_gemini(self, user_prompt: str, mood_data: Dict[str, Any], tracks: List[Dict[str, Any]]) -> Dict[str, Any]:
        track_list_str = "\n".join([
            f"- '{t['track']['title']}' by {t['track']['artist']} (Genre: {t['track']['genre']}, Match: {t['similarity_score']}%)"
            for t in tracks
        ])

        system_instruction = f"""
You are the AI Music Curator and resident DJ for "MoodBeats AI".
A listener just gave this mood input: "{user_prompt}"
Our KNN acoustic model calculated audio coordinates (Valence: {mood_data.get('valence')}, Energy: {mood_data.get('energy')}) and selected these nearest neighbors:
{track_list_str}

Please generate:
1. "playlist_story": An evocative 2-3 sentence narrative describing the emotional journey this playlist takes the listener on.
2. "dj_intro": A smooth 1-sentence radio DJ intro line to set the vibe before playing.
3. "track_insights": A list of short commentary snippets (1 sentence each) for why each track fits this mood.

Respond strictly in JSON format:
{{
  "playlist_story": "...",
  "dj_intro": "...",
  "track_insights": ["commentary 1", "commentary 2", ...]
}}
"""
        response = self.client.generate_content(system_instruction)
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        return json.loads(text)

    def _generate_narrative_offline(self, user_prompt: str, mood_data: Dict[str, Any], tracks: List[Dict[str, Any]]) -> Dict[str, Any]:
        mood_title = mood_data.get("mood_title", "Harmonic Session")
        category = mood_data.get("detected_mood_category", "Chill")
        first_track = tracks[0]["track"] if tracks else {"title": "The opening song", "artist": "the artist"}

        story_templates = {
            "Euphoric": f"This sonic spectrum ignites with vibrant frequencies designed to elevate your spirit. Starting with {first_track['title']}, the sequence amplifies kinetic energy and delivers an unstoppable euphoria that carries you through the clouds.",
            "Melancholic": f"A tender, introspective voyage into the blue hours. Beginning with the poignancy of {first_track['title']}, this playlist envelops you in warm vulnerability, allowing every unsaid emotion to find solace in deep acoustic resonance.",
            "Zen": f"Gently detaching you from sensory noise, these tracks weave an expansive sanctuary of stillness. Anchored by the ambient breath of {first_track['title']}, each chord unfolds like ripples across calm alpine waters.",
            "Chill / Lo-Fi": f"The warm glow of nostalgia and effortless focus. Anchored by the relaxed rhythms of {first_track['title']}, this journey pairs dusty keys and soothing harmonic pockets for your thoughts to wander freely.",
            "Cyberpunk": f"A nocturnal cruise beneath wet neon reflections and glowing cyber towers. Powered by the pulse of {first_track['title']}, these tracks synchronize driving synthesizer arpeggios with futuristic velocity.",
            "Workout": f"Maximum kinetic impact engineered to break limits. Kicking off with the unyielding drive of {first_track['title']}, this set locks you into an adrenaline-fueled cadence where quitting is not an option.",
            "Romantic": f"Silky textures and tender late-night conversations. Beginning with the warm embrace of {first_track['title']}, the groove glides through soulful chords, romantic basslines, and sweet harmonies.",
            "Dark Academia": f"Echoes through dimly lit libraries and rain-slicked cobblestones. Grounded by the evocative mastery of {first_track['title']}, this collection unfolds intricate classical counterpoints and brooding beauty."
        }

        dj_intros = {
            "Euphoric": "Turn up the monitors — we're dialing the energy straight to maximum joy.",
            "Melancholic": "Wrap yourself in the sound; tonight is for letting the memories breathe.",
            "Zen": "Take a deep breath in, let the tension fall away, and step into the silence.",
            "Chill / Lo-Fi": "Grab a hot cup, settle into your favorite chair, and let the groove take over.",
            "Cyberpunk": "Ignition engaged; we're cutting through the midnight fog with pure analog voltage.",
            "Workout": "Check your heartbeat and lock in — it's time to destroy your personal best.",
            "Romantic": "Dim the lights and let the velvet tones speak the words you've been feeling.",
            "Dark Academia": "Open the antique leather journal; the midnight study session has commenced."
        }

        insights = []
        for item in tracks:
            t = item["track"]
            sim = item["similarity_score"]
            insights.append(f"'{t['title']}' by {t['artist']} brings a {sim}% acoustic match, locking in the ideal {t['genre'].lower()} textures for this mood.")

        return {
            "playlist_story": story_templates.get(category, f"A customized {mood_title} journey curated via multi-dimensional KNN acoustic similarity."),
            "dj_intro": dj_intros.get(category, "Welcome to your customized AI music stream."),
            "track_insights": insights
        }

    def chat_refine(self, conversation_history: List[Dict[str, str]], current_vector: Dict[str, float]) -> Dict[str, Any]:
        """
        Interactive AI DJ Chatbot:
        Refines the current acoustic vector based on conversational feedback.
        """
        last_user_message = conversation_history[-1]["content"] if conversation_history else ""

        if self.is_gemini_active():
            try:
                system_prompt = f"""
You are the interactive AI DJ for MoodBeats.
The user is listening to music with these current acoustic features:
{json.dumps(current_vector)}

User request: "{last_user_message}"

Respond strictly with JSON:
{{
  "reply": "Conversational DJ reply (1-2 sentences)",
  "vector_adjustment": {{
    "valence": float,
    "energy": float,
    "acousticness": float,
    "danceability": float,
    "tempo": float
  }}
}}
Keep values within 0.0 to 1.0 (tempo between 60 and 180).
"""
                resp = self.client.generate_content(system_prompt)
                text = resp.text.strip()
                if text.startswith("```json"): text = text[7:]
                if text.startswith("```"): text = text[3:]
                if text.endswith("```"): text = text[:-3]
                return json.loads(text.strip())
            except Exception as e:
                print(f"[LLM Engine] Chat Gemini error: {e}")

        # Offline AI DJ chat parser
        lower_msg = last_user_message.lower()
        new_vec = dict(current_vector)
        reply = "I've recalibrated the acoustic frequencies to match your updated vibe."

        if any(w in lower_msg for w in ["faster", "tempo", "speed up", "quicker"]):
            new_vec["tempo"] = min(180.0, new_vec.get("tempo", 110.0) + 20.0)
            new_vec["energy"] = min(1.0, new_vec.get("energy", 0.5) + 0.15)
            reply = "Bumping the tempo and pushing up the BPM for higher momentum!"
        elif any(w in lower_msg for w in ["slower", "slow down", "chill out", "calm"]):
            new_vec["tempo"] = max(55.0, new_vec.get("tempo", 110.0) - 20.0)
            new_vec["energy"] = max(0.08, new_vec.get("energy", 0.5) - 0.20)
            reply = "Dialing down the velocity to let things breathe with relaxed pacing."
        elif any(w in lower_msg for w in ["happy", "cheerful", "more positive", "uplifting"]):
            new_vec["valence"] = min(1.0, new_vec.get("valence", 0.5) + 0.25)
            reply = "Infusing radiant positive valence and sunny harmonic tones into the mix."
        elif any(w in lower_msg for w in ["sad", "emotional", "melancholy", "crying"]):
            new_vec["valence"] = max(0.05, new_vec.get("valence", 0.5) - 0.25)
            reply = "Deepening the minor chords and emotional weight for that sweet melancholic ache."
        elif any(w in lower_msg for w in ["acoustic", "unplugged", "guitar", "piano"]):
            new_vec["acousticness"] = min(0.98, new_vec.get("acousticness", 0.5) + 0.35)
            reply = "Stripping away synthetic layers for raw, organic wooden acoustic tones."
        elif any(w in lower_msg for w in ["electronic", "synth", "bass", "beat"]):
            new_vec["acousticness"] = max(0.02, new_vec.get("acousticness", 0.5) - 0.35)
            new_vec["energy"] = min(1.0, new_vec.get("energy", 0.5) + 0.15)
            reply = "Cranking up the analog synths and punchy electronic basslines."

        return {
            "reply": reply,
            "vector_adjustment": new_vec
        }

# Global singleton
llm_engine = LLMEngine()
