/**
 * Interactive 2D PCA Mood Space Scatter Canvas (Audio Nebula)
 * Renders the high-dimensional acoustic dataset projected into 2D PCA space.
 * Features:
 * - Glowing celestial nodes for all 100 tracks
 * - Pulsing target beacon for user mood query
 * - KNN distance lines linking query to recommended neighbors
 * - Interactive hover tooltips & click-to-recalibrate capability
 */

class MoodSpaceMap {
  constructor(canvasId, onNodeClickCallback = null) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.tracks = [];
    this.queryPca = null;
    this.recommendedIds = new Set();
    this.hoveredTrack = null;
    this.onNodeClick = onNodeClickCallback;
    this.mousePos = { x: -100, y: -100 };
    this.animTime = 0;
    this.animationId = null;

    // Bounds for PCA mapping
    this.minX = -1.5;
    this.maxX = 1.5;
    this.minY = -1.5;
    this.maxY = 1.5;

    this.init();
  }

  init() {
    if (!this.canvas) return;
    this.resize();
    window.addEventListener('resize', () => this.resize());

    // Event listeners
    this.canvas.addEventListener('mousemove', (e) => this.handleMouseMove(e));
    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredTrack = null;
    });
    this.canvas.addEventListener('click', (e) => this.handleClick(e));

    this.startLoop();
  }

  resize() {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    this.canvas.width = rect.width * (window.devicePixelRatio || 1);
    this.canvas.height = rect.height * (window.devicePixelRatio || 1);
    this.updateBounds();
  }

  setTracks(tracks) {
    this.tracks = tracks;
    this.updateBounds();
  }

  updateBounds() {
    if (!this.tracks || this.tracks.length === 0) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const t of this.tracks) {
      if (t.pca_x < minX) minX = t.pca_x;
      if (t.pca_x > maxX) maxX = t.pca_x;
      if (t.pca_y < minY) minY = t.pca_y;
      if (t.pca_y > maxY) maxY = t.pca_y;
    }
    const pad = 0.25;
    this.minX = minX - pad;
    this.maxX = maxX + pad;
    this.minY = minY - pad;
    this.maxY = maxY + pad;
  }

  setQueryState(queryPca, recommendations = []) {
    this.queryPca = queryPca;
    this.recommendedIds = new Set(recommendations.map(r => r.track.id));
  }

  pcaToScreen(x, y) {
    const pad = 40;
    const w = this.canvas.width - pad * 2;
    const h = this.canvas.height - pad * 2;

    const normX = (x - this.minX) / (this.maxX - this.minX);
    const normY = (y - this.minY) / (this.maxY - this.minY);

    return {
      x: pad + normX * w,
      y: pad + (1.0 - normY) * h
    };
  }

  screenToPca(screenX, screenY) {
    const pad = 40;
    const w = this.canvas.width - pad * 2;
    const h = this.canvas.height - pad * 2;

    const normX = (screenX - pad) / w;
    const normY = 1.0 - ((screenY - pad) / h);

    return {
      x: this.minX + normX * (this.maxX - this.minX),
      y: this.minY + normY * (this.maxY - this.minY)
    };
  }

  handleMouseMove(e) {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / rect.width;
    const scaleY = this.canvas.height / rect.height;

    this.mousePos = {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY
    };

    // Find closest track within 14px
    let closest = null;
    let minDist = 16;

    for (const track of this.tracks) {
      const pos = this.pcaToScreen(track.pca_x, track.pca_y);
      const dist = Math.hypot(pos.x - this.mousePos.x, pos.y - this.mousePos.y);
      if (dist < minDist) {
        minDist = dist;
        closest = track;
      }
    }

    this.hoveredTrack = closest;
    this.canvas.style.cursor = closest ? 'pointer' : 'crosshair';
  }

  handleClick(e) {
    if (this.hoveredTrack) {
      if (this.onNodeClick) this.onNodeClick(this.hoveredTrack);
    }
  }

  startLoop() {
    const loop = () => {
      this.animTime += 0.03;
      this.draw();
      this.animationId = requestAnimationFrame(loop);
    };
    loop();
  }

  draw() {
    if (!this.ctx || !this.canvas) return;
    const w = this.canvas.width;
    const h = this.canvas.height;

    this.ctx.clearRect(0, 0, w, h);

    // 1. Draw Subtle Coordinate Grid & Center Crosshair
    this.ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
    this.ctx.lineWidth = 1;
    const center = this.pcaToScreen(0, 0);

    this.ctx.beginPath();
    this.ctx.moveTo(0, center.y);
    this.ctx.lineTo(w, center.y);
    this.ctx.moveTo(center.x, 0);
    this.ctx.lineTo(center.x, h);
    this.ctx.stroke();

    // Subtle Axis Labels
    this.ctx.font = '10px "Space Grotesk", monospace';
    this.ctx.fillStyle = 'rgba(148, 163, 184, 0.3)';
    this.ctx.fillText('+ Energy / Positivity →', w - 140, center.y - 8);
    this.ctx.fillText('↑ Acoustic / Introspective', center.x + 8, 20);

    // 2. Draw KNN Distance Lines to Recommended Neighbors
    if (this.queryPca && this.recommendedIds.size > 0) {
      const qPos = this.pcaToScreen(this.queryPca.x, this.queryPca.y);

      for (const track of this.tracks) {
        if (this.recommendedIds.has(track.id)) {
          const tPos = this.pcaToScreen(track.pca_x, track.pca_y);

          // Animated pulsing dashed line
          this.ctx.beginPath();
          this.ctx.moveTo(qPos.x, qPos.y);
          this.ctx.lineTo(tPos.x, tPos.y);
          this.ctx.strokeStyle = 'rgba(6, 182, 212, 0.45)';
          this.ctx.lineWidth = 1.5;
          this.ctx.setLineDash([4, 4]);
          this.ctx.lineDashOffset = -this.animTime * 10;
          this.ctx.stroke();
          this.ctx.setLineDash([]);
        }
      }
    }

    // 3. Draw All Music Nodes
    for (const track of this.tracks) {
      const pos = this.pcaToScreen(track.pca_x, track.pca_y);
      const isRec = this.recommendedIds.has(track.id);
      const isHover = this.hoveredTrack && this.hoveredTrack.id === track.id;

      const baseColor = track.color_accent || '#8b5cf6';
      const nodeRadius = isRec ? 7 : (isHover ? 6 : 4);

      if (isRec) {
        // Glowing halo for recommendations
        this.ctx.beginPath();
        this.ctx.arc(pos.x, pos.y, nodeRadius + 5 + Math.sin(this.animTime * 2) * 2, 0, Math.PI * 2);
        this.ctx.fillStyle = 'rgba(6, 182, 212, 0.2)';
        this.ctx.fill();
      }

      this.ctx.beginPath();
      this.ctx.arc(pos.x, pos.y, nodeRadius, 0, Math.PI * 2);
      this.ctx.fillStyle = isRec ? '#06b6d4' : (isHover ? '#fff' : baseColor);
      this.ctx.shadowBlur = isRec ? 12 : 5;
      this.ctx.shadowColor = isRec ? '#06b6d4' : baseColor;
      this.ctx.fill();
      this.ctx.shadowBlur = 0;
    }

    // 4. Draw User Query Beacon (Pulsing Target Ring)
    if (this.queryPca) {
      const qPos = this.pcaToScreen(this.queryPca.x, this.queryPca.y);
      const pulseSize = 10 + Math.sin(this.animTime * 3) * 4;

      // Outer ripple
      this.ctx.beginPath();
      this.ctx.arc(qPos.x, qPos.y, pulseSize + 8, 0, Math.PI * 2);
      this.ctx.strokeStyle = 'rgba(244, 63, 94, 0.4)';
      this.ctx.lineWidth = 1.5;
      this.ctx.stroke();

      // Core beacon
      this.ctx.beginPath();
      this.ctx.arc(qPos.x, qPos.y, 6, 0, Math.PI * 2);
      this.ctx.fillStyle = '#f43f5e';
      this.ctx.shadowBlur = 15;
      this.ctx.shadowColor = '#f43f5e';
      this.ctx.fill();
      this.ctx.shadowBlur = 0;

      // Label
      this.ctx.font = 'bold 11px "Space Grotesk", monospace';
      this.ctx.fillStyle = '#f43f5e';
      this.ctx.fillText('YOU (TARGET MOOD)', qPos.x + 12, qPos.y + 4);
    }

    // 5. Draw Hover Tooltip
    if (this.hoveredTrack) {
      const pos = this.pcaToScreen(this.hoveredTrack.pca_x, this.hoveredTrack.pca_y);
      const isRec = this.recommendedIds.has(this.hoveredTrack.id);

      const title = this.hoveredTrack.title;
      const subtitle = `${this.hoveredTrack.artist} • ${this.hoveredTrack.genre}`;
      const recBadge = isRec ? "★ TOP KNN MATCH" : `Mood: ${this.hoveredTrack.mood_category}`;

      this.ctx.font = 'bold 12px "Plus Jakarta Sans", sans-serif';
      const titleWidth = this.ctx.measureText(title).width;
      this.ctx.font = '11px "Plus Jakarta Sans", sans-serif';
      const subWidth = this.ctx.measureText(subtitle).width;
      const boxWidth = Math.max(titleWidth, subWidth, 140) + 24;
      const boxHeight = 60;

      let boxX = pos.x + 12;
      let boxY = pos.y - 70;

      if (boxX + boxWidth > w) boxX = pos.x - boxWidth - 12;
      if (boxY < 10) boxY = pos.y + 16;

      // Tooltip Card
      this.ctx.fillStyle = 'rgba(12, 16, 33, 0.94)';
      this.ctx.strokeStyle = isRec ? '#06b6d4' : 'rgba(255, 255, 255, 0.2)';
      this.ctx.lineWidth = 1;
      this.ctx.beginPath();
      this.ctx.roundRect(boxX, boxY, boxWidth, boxHeight, 8);
      this.ctx.fill();
      this.ctx.stroke();

      // Tooltip Content
      this.ctx.font = 'bold 12px "Plus Jakarta Sans", sans-serif';
      this.ctx.fillStyle = '#fff';
      this.ctx.fillText(title, boxX + 12, boxY + 20);

      this.ctx.font = '10px "Plus Jakarta Sans", sans-serif';
      this.ctx.fillStyle = '#94a3b8';
      this.ctx.fillText(subtitle, boxX + 12, boxY + 36);

      this.ctx.font = 'bold 9px "Space Grotesk", monospace';
      this.ctx.fillStyle = isRec ? '#34d399' : '#a855f7';
      this.ctx.fillText(recBadge, boxX + 12, boxY + 50);
    }
  }
}

window.MoodSpaceMap = MoodSpaceMap;
