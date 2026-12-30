/**
 * Real-Time Canvas Audio Visualizer & Web Audio Melody Synthesizer
 * Provides procedural audio synthesis for track previews and responsive neon wave visualizer.
 */

class AudioVisualizerEngine {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.audioCtx = null;
    this.isPlaying = false;
    this.currentTrack = null;
    this.melodyInterval = null;
    this.particleArray = [];
    this.animationFrame = null;
    this.initCanvas();
  }

  initCanvas() {
    if (!this.canvas) return;
    this.resize();
    window.addEventListener('resize', () => this.resize());
    this.createParticles();
    this.drawIdle();
  }

  resize() {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    this.canvas.width = rect.width * window.devicePixelRatio || 300;
    this.canvas.height = rect.height * window.devicePixelRatio || 40;
  }

  createParticles() {
    this.particleArray = [];
    for (let i = 0; i < 30; i++) {
      this.particleArray.push({
        x: Math.random() * (this.canvas ? this.canvas.width : 300),
        y: Math.random() * (this.canvas ? this.canvas.height : 40),
        size: Math.random() * 2 + 1,
        speedX: (Math.random() - 0.5) * 1.5,
        speedY: (Math.random() - 0.5) * 1.5,
        alpha: Math.random() * 0.7 + 0.3
      });
    }
  }

  ensureAudioContext() {
    if (!this.audioCtx) {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      this.audioCtx = new AudioContextClass();
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume();
    }
  }

  midiToFreq(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  playTrack(track) {
    this.ensureAudioContext();
    this.stop();

    this.isPlaying = true;
    this.currentTrack = track;

    // Update UI Now Playing indicators
    const titleEl = document.getElementById('nowPlayingTitle');
    const artistEl = document.getElementById('nowPlayingArtist');
    if (titleEl) titleEl.textContent = track.title;
    if (artistEl) artistEl.textContent = `${track.artist} • ${track.genre} (${track.tempo} BPM)`;

    const melody = track.preview_melody || [60, 64, 67, 71, 72, 71, 67, 64];
    const tempo = track.tempo || 120.0;
    const noteDuration = (60.0 / tempo) * 500; // ms per eighth note

    let noteIdx = 0;
    const playNextNote = () => {
      if (!this.isPlaying) return;
      const midi = melody[noteIdx % melody.length];
      this.synthNote(midi, noteDuration / 1000);
      noteIdx++;
    };

    playNextNote();
    this.melodyInterval = setInterval(playNextNote, noteDuration);

    this.animateActive();
  }

  synthNote(midiNote, durationSec) {
    if (!this.audioCtx) return;
    try {
      const now = this.audioCtx.currentTime;
      const osc = this.audioCtx.createOscillator();
      const gainNode = this.audioCtx.createGain();
      const filter = this.audioCtx.createBiquadFilter();

      // Atmospheric synthesizer sound
      osc.type = 'sine';
      osc.frequency.setValueAtTime(this.midiToFreq(midiNote), now);

      // Lowpass filter for warm harmonic character
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(1200, now);
      filter.frequency.exponentialRampToValueAtTime(300, now + durationSec);

      // Smooth attack and decay envelope
      gainNode.gain.setValueAtTime(0.001, now);
      gainNode.gain.linearRampToValueAtTime(0.18, now + 0.05);
      gainNode.gain.exponentialRampToValueAtTime(0.001, now + durationSec * 0.95);

      osc.connect(filter);
      filter.connect(gainNode);
      gainNode.connect(this.audioCtx.destination);

      osc.start(now);
      osc.stop(now + durationSec);
    } catch (e) {
      console.warn("Audio synth warning:", e);
    }
  }

  stop() {
    this.isPlaying = false;
    this.currentTrack = null;
    if (this.melodyInterval) {
      clearInterval(this.melodyInterval);
      this.melodyInterval = null;
    }
    if (this.animationFrame) {
      cancelAnimationFrame(this.animationFrame);
      this.animationFrame = null;
    }
    this.drawIdle();
  }

  drawIdle() {
    if (!this.ctx || !this.canvas) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ctx.clearRect(0, 0, w, h);

    const bars = 24;
    const barWidth = (w / bars) - 3;

    for (let i = 0; i < bars; i++) {
      const barHeight = 4 + Math.sin(i * 0.4) * 2;
      const x = i * (barWidth + 3);
      const y = h - barHeight - 4;

      this.ctx.fillStyle = 'rgba(148, 163, 184, 0.25)';
      this.ctx.beginPath();
      this.ctx.roundRect(x, y, barWidth, barHeight, 2);
      this.ctx.fill();
    }
  }

  animateActive() {
    if (!this.isPlaying || !this.ctx || !this.canvas) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ctx.clearRect(0, 0, w, h);

    const time = Date.now() * 0.006;
    const bars = 26;
    const barWidth = (w / bars) - 3;

    // Glowing neon gradient
    const gradient = this.ctx.createLinearGradient(0, 0, w, 0);
    gradient.addColorStop(0, '#06b6d4');
    gradient.addColorStop(0.5, '#8b5cf6');
    gradient.addColorStop(1, '#f43f5e');

    for (let i = 0; i < bars; i++) {
      // Dynamic frequency wave formula
      const wave = Math.sin(time + i * 0.5) * 0.5 + 0.5;
      const wave2 = Math.cos(time * 0.8 + i * 0.3) * 0.5 + 0.5;
      const combined = (wave * 0.6 + wave2 * 0.4);
      const barHeight = Math.max(6, combined * (h * 0.85));

      const x = i * (barWidth + 3);
      const y = h - barHeight - 2;

      this.ctx.fillStyle = gradient;
      this.ctx.shadowBlur = 10;
      this.ctx.shadowColor = 'rgba(6, 182, 212, 0.6)';
      this.ctx.beginPath();
      this.ctx.roundRect(x, y, barWidth, barHeight, 3);
      this.ctx.fill();
      this.ctx.shadowBlur = 0;
    }

    this.animationFrame = requestAnimationFrame(() => this.animateActive());
  }
}

window.AudioVisualizerEngine = AudioVisualizerEngine;
