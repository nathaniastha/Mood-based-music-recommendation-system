/**
 * Acoustic Feature Radar / Spider Chart Component
 * Visualizes multi-dimensional audio fingerprints comparing Target Mood Vector vs Track Vector.
 */

class AcousticRadarChart {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.axes = [
      { key: 'valence', label: 'Valence (Happiness)' },
      { key: 'energy', label: 'Energy (Intensity)' },
      { key: 'danceability', label: 'Danceability' },
      { key: 'acousticness', label: 'Acousticness' },
      { key: 'instrumentalness', label: 'Instrumental' },
      { key: 'tempo_norm', label: 'Tempo (BPM)' }
    ];
    this.targetData = null;
    this.trackData = null;
    this.trackTitle = "No track selected";
    this.init();
  }

  init() {
    if (!this.canvas) return;
    this.resize();
    window.addEventListener('resize', () => {
      this.resize();
      this.render();
    });
  }

  resize() {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    this.canvas.width = rect.width * (window.devicePixelRatio || 1);
    this.canvas.height = rect.height * (window.devicePixelRatio || 1);
  }

  updateData(targetVector, track = null) {
    this.targetData = targetVector;
    if (track) {
      this.trackData = {
        valence: track.valence,
        energy: track.energy,
        danceability: track.danceability,
        acousticness: track.acousticness,
        instrumentalness: track.instrumentalness,
        tempo_norm: Math.min(1.0, Math.max(0.0, (track.tempo - 50.0) / 150.0))
      };
      this.trackTitle = `${track.title} (${track.artist})`;
    } else {
      this.trackData = null;
      this.trackTitle = "Select a song card to compare";
    }
    this.render();
  }

  render() {
    if (!this.ctx || !this.canvas) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const centerX = w / 2;
    const centerY = h / 2 + 10;
    const radius = Math.min(centerX, centerY) - 45;

    this.ctx.clearRect(0, 0, w, h);

    const totalAxes = this.axes.length;
    const angleStep = (Math.PI * 2) / totalAxes;

    // 1. Draw Background Concentric Webs
    const levels = 5;
    for (let l = 1; l <= levels; l++) {
      const levelRadius = (radius / levels) * l;
      this.ctx.beginPath();
      for (let i = 0; i < totalAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const x = centerX + Math.cos(angle) * levelRadius;
        const y = centerY + Math.sin(angle) * levelRadius;
        if (i === 0) this.ctx.moveTo(x, y);
        else this.ctx.lineTo(x, y);
      }
      this.ctx.closePath();
      this.ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
      this.ctx.lineWidth = 1;
      this.ctx.stroke();

      // Axis scale text
      if (l % 2 === 0) {
        this.ctx.fillStyle = 'rgba(148, 163, 184, 0.4)';
        this.ctx.font = '10px "Space Grotesk", monospace';
        this.ctx.fillText(`${(l * 0.2).toFixed(1)}`, centerX + 4, centerY - levelRadius + 12);
      }
    }

    // 2. Draw Spoke Lines & Labels
    this.ctx.font = '11px "Plus Jakarta Sans", sans-serif';
    this.ctx.fillStyle = '#94a3b8';
    this.ctx.textAlign = 'center';
    this.ctx.textBaseline = 'middle';

    for (let i = 0; i < totalAxes; i++) {
      const angle = i * angleStep - Math.PI / 2;
      const x = centerX + Math.cos(angle) * radius;
      const y = centerY + Math.sin(angle) * radius;

      // Axis spoke
      this.ctx.beginPath();
      this.ctx.moveTo(centerX, centerY);
      this.ctx.lineTo(x, y);
      this.ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
      this.ctx.stroke();

      // Label positioning
      const labelDist = radius + 22;
      const labelX = centerX + Math.cos(angle) * labelDist;
      const labelY = centerY + Math.sin(angle) * labelDist;
      this.ctx.fillText(this.axes[i].label, labelX, labelY);
    }

    // 3. Draw Target Mood Vector Polygon (Neon Violet / Cyan)
    if (this.targetData) {
      this.drawPolygon(
        this.targetData,
        centerX,
        centerY,
        radius,
        angleStep,
        'rgba(6, 182, 212, 0.25)',
        '#06b6d4',
        2
      );
    }

    // 4. Draw Selected Track Vector Polygon (Vibrant Pink / Magenta)
    if (this.trackData) {
      this.drawPolygon(
        this.trackData,
        centerX,
        centerY,
        radius,
        angleStep,
        'rgba(244, 63, 94, 0.25)',
        '#f43f5e',
        2.5
      );
    }

    // 5. Draw Legend at Top Left
    this.ctx.font = '12px "Plus Jakarta Sans", sans-serif';
    this.ctx.textAlign = 'left';

    // Target legend
    this.ctx.fillStyle = '#06b6d4';
    this.ctx.fillRect(20, 20, 12, 12);
    this.ctx.fillStyle = '#e2e8f0';
    this.ctx.fillText('Target Mood Signature', 40, 29);

    // Track legend
    this.ctx.fillStyle = '#f43f5e';
    this.ctx.fillRect(20, 42, 12, 12);
    this.ctx.fillStyle = '#e2e8f0';
    this.ctx.fillText(this.trackTitle, 40, 51);
  }

  drawPolygon(dataObj, cx, cy, maxRadius, angleStep, fillColor, strokeColor, lineWidth) {
    this.ctx.beginPath();
    const totalAxes = this.axes.length;

    for (let i = 0; i < totalAxes; i++) {
      const key = this.axes[i].key;
      let val = dataObj[key] !== undefined ? dataObj[key] : 0.5;
      val = Math.max(0.0, Math.min(1.0, val));

      const angle = i * angleStep - Math.PI / 2;
      const r = val * maxRadius;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;

      if (i === 0) this.ctx.moveTo(x, y);
      else this.ctx.lineTo(x, y);
    }

    this.ctx.closePath();
    this.ctx.fillStyle = fillColor;
    this.ctx.fill();

    this.ctx.strokeStyle = strokeColor;
    this.ctx.lineWidth = lineWidth;
    this.ctx.shadowBlur = 8;
    this.ctx.shadowColor = strokeColor;
    this.ctx.stroke();
    this.ctx.shadowBlur = 0;

    // Draw vertex markers
    for (let i = 0; i < totalAxes; i++) {
      const key = this.axes[i].key;
      let val = dataObj[key] !== undefined ? dataObj[key] : 0.5;
      val = Math.max(0.0, Math.min(1.0, val));

      const angle = i * angleStep - Math.PI / 2;
      const r = val * maxRadius;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;

      this.ctx.beginPath();
      this.ctx.arc(x, y, 4, 0, Math.PI * 2);
      this.ctx.fillStyle = strokeColor;
      this.ctx.fill();
    }
  }
}

window.AcousticRadarChart = AcousticRadarChart;
