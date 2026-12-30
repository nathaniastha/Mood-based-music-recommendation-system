/**
 * Main Frontend Application Controller
 * Coordinates UI events, ML inference requests, LLM vibe narratives, and audio visualizer.
 */

class MoodRecommenderApp {
  constructor() {
    this.state = {
      currentVector: {
        valence: 0.92,
        energy: 0.88,
        danceability: 0.82,
        acousticness: 0.05,
        instrumentalness: 0.10,
        tempo_norm: 0.52
      },
      currentK: 6,
      currentMetric: 'cosine',
      activePreset: 'euphoric',
      recommendations: [],
      queryPca: null,
      selectedTrack: null,
      chatMessages: [
        { role: 'assistant', text: 'Hey there! I am your AI Music Curator. Describe what you are feeling, or ask me to adjust the tempo, energy, or vibe anytime.' }
      ],
      isGeminiActive: false
    };

    this.visualizer = null;
    this.radarChart = null;
    this.moodMap = null;

    this.init();
  }

  async init() {
    // 1. Initialize Visual Components
    this.visualizer = new AudioVisualizerEngine('freqCanvas');
    this.radarChart = new AcousticRadarChart('radarCanvas');
    this.moodMap = new MoodSpaceMap('mapCanvas', (track) => {
      this.handleSelectTrack(track);
    });

    // 2. Fetch Initial Dataset & Galaxy Positions
    await this.fetchMoodSpace();
    await this.fetchStats();

    // 3. Bind UI Event Listeners
    this.bindEvents();

    // 4. Run Initial Recommendation for Euphoric
    this.triggerRecommendation({ preset: 'euphoric' });
  }

  bindEvents() {
    // Prompt Generate Button
    const btnGenerate = document.getElementById('btnGenerate');
    if (btnGenerate) {
      btnGenerate.addEventListener('click', () => {
        const promptText = document.getElementById('promptInput').value.trim();
        if (promptText) {
          this.triggerRecommendation({ prompt: promptText });
        } else {
          this.triggerRecommendation({ preset: this.state.activePreset });
        }
      });
    }

    // Quick Vibe Chips
    document.querySelectorAll('.vibe-chip').forEach(chip => {
      chip.addEventListener('click', () => {
        const text = chip.getAttribute('data-prompt');
        const input = document.getElementById('promptInput');
        if (input) {
          input.value = text;
          this.triggerRecommendation({ prompt: text });
        }
      });
    });

    // Mood Archetype Buttons
    document.querySelectorAll('.archetype-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.archetype-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const presetKey = btn.getAttribute('data-preset');
        this.state.activePreset = presetKey;
        this.triggerRecommendation({ preset: presetKey });
      });
    });

    // Fine-Tuning Range Sliders
    ['valence', 'energy', 'danceability', 'acousticness', 'instrumentalness', 'tempo'].forEach(feat => {
      const slider = document.getElementById(`slider_${feat}`);
      const valDisplay = document.getElementById(`val_${feat}`);
      if (slider) {
        slider.addEventListener('input', () => {
          let val = parseFloat(slider.value);
          if (valDisplay) valDisplay.textContent = feat === 'tempo' ? `${val} BPM` : val.toFixed(2);
          
          if (feat === 'tempo') {
            this.state.currentVector.tempo_norm = Math.min(1.0, Math.max(0.0, (val - 50.0) / 150.0));
          } else {
            this.state.currentVector[feat] = val;
          }
          this.radarChart.updateData(this.state.currentVector, this.state.selectedTrack);
        });

        // Trigger on change (after dragging stops)
        slider.addEventListener('change', () => {
          this.triggerRecommendation({ customVector: this.getCurrentSlidersVector() });
        });
      }
    });

    // Metric & K Selectors
    const metricSel = document.getElementById('metricSelect');
    if (metricSel) {
      metricSel.addEventListener('change', (e) => {
        this.state.currentMetric = e.target.value;
        this.triggerRecommendation({ customVector: this.getCurrentSlidersVector() });
      });
    }

    const kSel = document.getElementById('kSelect');
    if (kSel) {
      kSel.addEventListener('change', (e) => {
        this.state.currentK = parseInt(e.target.value);
        this.triggerRecommendation({ customVector: this.getCurrentSlidersVector() });
      });
    }

    // Viz Tab Buttons
    document.querySelectorAll('.viz-tab-btn').forEach(tabBtn => {
      tabBtn.addEventListener('click', () => {
        document.querySelectorAll('.viz-tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.viz-panel').forEach(p => p.classList.remove('active'));

        tabBtn.classList.add('active');
        const targetId = tabBtn.getAttribute('data-target');
        const panel = document.getElementById(targetId);
        if (panel) panel.classList.add('active');

        // Re-render canvases upon visibility switch
        if (targetId === 'tabRadar') this.radarChart.resize(), this.radarChart.render();
        if (targetId === 'tabGalaxy') this.moodMap.resize();
      });
    });

    // AI DJ Chat Drawer
    const chatToggle = document.getElementById('chatToggle');
    const chatDrawer = document.getElementById('chatDrawer');
    const btnCloseChat = document.getElementById('btnCloseChat');
    const btnSendChat = document.getElementById('btnSendChat');
    const chatInput = document.getElementById('chatInput');

    if (chatToggle && chatDrawer) {
      chatToggle.addEventListener('click', () => {
        chatDrawer.classList.toggle('open');
      });
    }
    if (btnCloseChat && chatDrawer) {
      btnCloseChat.addEventListener('click', () => {
        chatDrawer.classList.remove('open');
      });
    }

    const sendUserChat = async () => {
      const msg = chatInput.value.trim();
      if (!msg) return;

      chatInput.value = '';
      this.appendChatMessage('user', msg);

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: [{ role: 'user', content: msg }],
            current_vector: this.getCurrentSlidersVector(),
            k: this.state.currentK,
            metric: this.state.currentMetric
          })
        });

        const data = await res.json();
        if (data.status === 'success') {
          this.appendChatMessage('assistant', data.dj_reply);
          this.updateSlidersFromVector(data.updated_vector);
          this.updateUIRecommendations(data);
        }
      } catch (err) {
        console.error("Chat error:", err);
        this.appendChatMessage('assistant', "I adjusted the vibe based on your request!");
      }
    };

    if (btnSendChat) btnSendChat.addEventListener('click', sendUserChat);
    if (chatInput) {
      chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendUserChat();
      });
    }

    // Modal API Key
    const btnApiKey = document.getElementById('btnApiKey');
    const apiKeyModal = document.getElementById('apiKeyModal');
    const btnCloseModal = document.getElementById('btnCloseModal');
    const btnSaveKey = document.getElementById('btnSaveKey');

    if (btnApiKey && apiKeyModal) {
      btnApiKey.addEventListener('click', () => apiKeyModal.classList.add('open'));
    }
    if (btnCloseModal && apiKeyModal) {
      btnCloseModal.addEventListener('click', () => apiKeyModal.classList.remove('open'));
    }
    if (btnSaveKey) {
      btnSaveKey.addEventListener('click', async () => {
        const key = document.getElementById('geminiKeyInput').value.trim();
        if (key) {
          try {
            const res = await fetch('/api/config-key', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ api_key: key })
            });
            const d = await res.json();
            this.state.isGeminiActive = d.is_gemini_active;
            this.updateModelStatusBadge();
            apiKeyModal.classList.remove('open');
            alert("Gemini API Key configured successfully!");
          } catch (e) {
            alert("Failed to update API key");
          }
        }
      });
    }
  }

  getCurrentSlidersVector() {
    return {
      valence: parseFloat(document.getElementById('slider_valence').value),
      energy: parseFloat(document.getElementById('slider_energy').value),
      danceability: parseFloat(document.getElementById('slider_danceability').value),
      acousticness: parseFloat(document.getElementById('slider_acousticness').value),
      instrumentalness: parseFloat(document.getElementById('slider_instrumentalness').value),
      tempo: parseFloat(document.getElementById('slider_tempo').value)
    };
  }

  updateSlidersFromVector(vec) {
    for (const [k, v] of Object.entries(vec)) {
      const slider = document.getElementById(`slider_${k}`);
      const valDisp = document.getElementById(`val_${k}`);
      if (slider && v !== undefined) {
        slider.value = v;
        if (valDisp) valDisp.textContent = k === 'tempo' ? `${Math.round(v)} BPM` : Number(v).toFixed(2);
      }
    }
    this.state.currentVector = {
      valence: vec.valence || 0.5,
      energy: vec.energy || 0.5,
      danceability: vec.danceability || 0.5,
      acousticness: vec.acousticness || 0.5,
      instrumentalness: vec.instrumentalness || 0.1,
      tempo_norm: vec.tempo ? Math.min(1.0, Math.max(0.0, (vec.tempo - 50) / 150)) : 0.5
    };
  }

  async fetchMoodSpace() {
    try {
      const res = await fetch('/api/mood-space');
      const data = await res.json();
      if (data.status === 'success') {
        this.moodMap.setTracks(data.tracks);
      }
    } catch (e) {
      console.warn("Could not load mood space:", e);
    }
  }

  async fetchStats() {
    try {
      const res = await fetch('/api/stats');
      const data = await res.json();
      this.state.isGeminiActive = data.is_gemini_active;
      this.updateModelStatusBadge();
    } catch (e) {
      console.warn("Could not load stats:", e);
    }
  }

  updateModelStatusBadge() {
    const badge = document.getElementById('modelStatusBadge');
    if (badge) {
      if (this.state.isGeminiActive) {
        badge.innerHTML = `<span class="status-dot"></span> Gemini 1.5 Flash + KNN Engine`;
      } else {
        badge.innerHTML = `<span class="status-dot" style="background:#06b6d4;box-shadow:0 0 10px #06b6d4;"></span> Hybrid NLP + KNN Engine`;
      }
    }
  }

  async triggerRecommendation(params) {
    const btn = document.getElementById('btnGenerate');
    if (btn) {
      btn.innerHTML = `<span class="spinner"></span> Synthesizing Mood Spectrum...`;
      btn.style.opacity = '0.75';
    }

    try {
      const payload = {
        k: this.state.currentK,
        metric: this.state.currentMetric
      };

      if (params.prompt) payload.prompt = params.prompt;
      else if (params.preset) payload.preset = params.preset;
      else if (params.customVector) payload.custom_vector = params.customVector;

      const res = await fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (data.status === 'success') {
        this.updateUIRecommendations(data);
      }
    } catch (err) {
      console.error("Recommendation error:", err);
    } finally {
      if (btn) {
        btn.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg> Generate Mood Matches`;
        btn.style.opacity = '1';
      }
    }
  }

  updateUIRecommendations(data) {
    this.state.recommendations = data.recommendations || [];
    this.state.queryPca = data.query_pca;

    // 1. Update Sliders with Target Vector
    if (data.target_vector) {
      this.updateSlidersFromVector(data.target_vector);
    }

    // 2. Update Narrative Card
    const qa = data.query_analysis || {};
    const vn = data.vibe_narrative || {};

    const tagContainer = document.getElementById('vibeTagList');
    if (tagContainer) {
      const tags = qa.emotion_tags || ['vibe', 'harmonic'];
      tagContainer.innerHTML = tags.map(t => `<span class="vibe-pill">#${t}</span>`).join('');
    }

    const titleEl = document.getElementById('narrativeTitle');
    if (titleEl) titleEl.textContent = qa.mood_title || "Vibe Session";

    const storyEl = document.getElementById('narrativeStory');
    if (storyEl) storyEl.textContent = vn.playlist_story || qa.reasoning || "Harmonic acoustic transition.";

    const djEl = document.getElementById('djIntroText');
    if (djEl) djEl.textContent = `"${vn.dj_intro || "Here is your soundscape for right now."}"`;

    // 3. Update Visualizations
    this.radarChart.updateData(this.state.currentVector, null);
    this.moodMap.setQueryState(data.query_pca, this.state.recommendations);

    // 4. Render Track Cards
    this.renderTrackCards(this.state.recommendations, vn.track_insights || []);
  }

  renderTrackCards(recommendations, insights) {
    const container = document.getElementById('tracksContainer');
    if (!container) return;

    if (!recommendations || recommendations.length === 0) {
      container.innerHTML = `<p style="color:var(--text-muted);grid-column:1/-1;">No songs matched this specific frequency.</p>`;
      return;
    }

    container.innerHTML = recommendations.map((item, idx) => {
      const t = item.track;
      const sim = item.similarity_score;
      const insight = insights[idx] || `Acoustic match with ${t.genre} textures.`;
      const spotifyUrl = `https://open.spotify.com/search/${encodeURIComponent(t.title + ' ' + t.artist)}`;

      return `
        <div class="track-card" id="card_${t.id}" data-id="${t.id}">
          <div class="track-card-top">
            <span class="track-match-badge">${sim}% MATCH</span>
            <span class="track-genre-badge">${t.genre} • ${t.year}</span>
          </div>

          <div class="track-meta">
            <h3 title="${t.title}">${t.title}</h3>
            <p>${t.artist}</p>
          </div>

          <div class="track-insight-quote">${insight}</div>

          <div class="track-actions">
            <button class="btn-play-preview" onclick="window.moodApp.handlePlayTrack('${t.id}')">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg>
              Play Preview
            </button>
            <a href="${spotifyUrl}" target="_blank" rel="noopener noreferrer" class="spotify-link">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0C5.4 0 0 5.4 0 12s5.4 12 12 12 12-5.4 12-12S18.66 0 12 0zm5.521 17.34c-.24.359-.66.48-1.021.24-2.82-1.74-6.36-2.101-10.561-1.141-.418.122-.779-.179-.899-.539-.12-.421.18-.78.54-.9 4.56-1.021 8.52-.6 11.64 1.32.42.18.479.659.301 1.02zm1.44-3.3c-.301.42-.841.6-1.262.3-3.239-1.98-8.159-2.58-11.939-1.38-.479.12-1.02-.12-1.14-.6-.12-.48.12-1.021.6-1.141C9.6 9.9 15 10.561 18.72 12.84c.361.181.54.78.241 1.2zm.12-3.36C15.24 8.4 8.82 8.16 5.16 9.301c-.6.179-1.2-.181-1.38-.721-.18-.601.18-1.2.72-1.381 4.26-1.26 11.28-1.02 15.721 1.621.539.3.719 1.02.419 1.56-.299.421-1.02.599-1.559.3z"/></svg>
              Spotify
            </a>
          </div>
        </div>
      `;
    }).join('');
  }

  handlePlayTrack(trackId) {
    const match = this.state.recommendations.find(r => r.track.id === trackId);
    if (!match) return;

    const track = match.track;
    this.state.selectedTrack = track;

    // Visual card state
    document.querySelectorAll('.track-card').forEach(c => c.classList.remove('playing'));
    const activeCard = document.getElementById(`card_${trackId}`);
    if (activeCard) activeCard.classList.add('playing');

    // Trigger procedural Web Audio melody and frequency animation
    this.visualizer.playTrack(track);

    // Update Radar Chart comparison
    this.radarChart.updateData(this.state.currentVector, track);
  }

  handleSelectTrack(track) {
    this.state.selectedTrack = track;
    this.radarChart.updateData(this.state.currentVector, track);
  }

  appendChatMessage(role, text) {
    const list = document.getElementById('chatMessagesList');
    if (!list) return;

    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${role}`;
    bubble.textContent = text;
    list.appendChild(bubble);
    list.scrollTop = list.scrollHeight;
  }
}

// Instantiate on DOM load
window.addEventListener('DOMContentLoaded', () => {
  window.moodApp = new MoodRecommenderApp();
});
