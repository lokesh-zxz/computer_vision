/**
 * MODULE 5: OUTPUT INTERFACE & ANTIGRAVITY SPATIAL UI
 * 1. Three.js 3D floating holographic hand wireframe with real-time coordinate mapping.
 * 2. Web Audio procedural acoustic feedback chime (< 5ms latency).
 * 3. Context-adaptive expressive speech synthesis (pitch/rate sentiment modulation).
 * 4. Spatial visual ripples, calibration glow, and reduced-motion support.
 */

export class SpatialUIEngine {
  constructor(containerElement) {
    this.container = containerElement;

    // Three.js instances
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.jointMeshes = [];
    this.boneLines = [];
    this.particles = null;
    this.pointLight = null;
    this.calibrationRing = null;

    // Web Audio Synthesizer
    this.audioCtx = null;
    this.isMuted = false;

    // Speech Synthesis
    this.synth = window.speechSynthesis || null;
    this.preferredVoice = null;
    this.isSpeaking = false;

    // Accessibility: respect reduced motion preference
    this.prefersReducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // Sentiment theme color map
    this.SENTIMENT_COLORS = {
      conversational: 0x00f2fe, // Electric Cyan
      urgent: 0xff2a5f,         // Hyper Crimson
      question: 0xffb703,       // Luminescent Amber
      affirmative: 0x10b981     // Neon Emerald
    };
    this.currentThemeHex = this.SENTIMENT_COLORS.conversational;

    // MediaPipe joint connection pairs
    this.CONNECTIONS = [
      [0, 1], [1, 2], [2, 3], [3, 4],           // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],           // Index
      [0, 9], [9, 10], [10, 11], [11, 12],      // Middle
      [0, 13], [13, 14], [14, 15], [15, 16],    // Ring
      [0, 17], [17, 18], [18, 19], [19, 20],    // Pinky
      [5, 9], [9, 13], [13, 17]                 // Palm cross links
    ];

    this._initAudio();
    this._initSpeechVoices();
  }

  /**
   * Initializes the Three.js 3D spatial viewport with graceful fallback if CDN is offline.
   */
  initThreeScene() {
    if (!this.container || typeof window.THREE === "undefined") {
      console.warn("Three.js unavailable; skipping 3D WebGL viewport initialization.");
      return;
    }

    const width = this.container.clientWidth || 800;
    const height = this.container.clientHeight || 600;

    this.scene = new window.THREE.Scene();
    this.camera = new window.THREE.PerspectiveCamera(50, width / height, 0.1, 100);
    this.camera.position.set(0, 0, 2.8);

    this.renderer = new window.THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance"
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.container.appendChild(this.renderer.domElement);

    // Dynamic Lighting
    const ambientLight = new window.THREE.AmbientLight(0xffffff, 0.6);
    this.scene.add(ambientLight);

    this.pointLight = new window.THREE.PointLight(this.currentThemeHex, 3, 10);
    this.pointLight.position.set(0, 1, 2);
    this.scene.add(this.pointLight);

    // Spatial calibration halo ring centered in viewport
    const ringGeo = new window.THREE.RingGeometry(0.62, 0.645, 64);
    const ringMat = new window.THREE.MeshBasicMaterial({
      color: this.currentThemeHex,
      side: window.THREE.DoubleSide,
      transparent: true,
      opacity: 0.25
    });
    this.calibrationRing = new window.THREE.Mesh(ringGeo, ringMat);
    this.calibrationRing.position.set(0, 0, -0.4);
    this.scene.add(this.calibrationRing);

    // Create 21 holographic joint nodes (fingertips slightly larger for depth clarity)
    const baseGeo = new window.THREE.SphereGeometry(0.024, 16, 16);
    const tipGeo = new window.THREE.SphereGeometry(0.032, 16, 16);
    const tipIndices = new Set([4, 8, 12, 16, 20]);

    const jointMat = new window.THREE.MeshStandardMaterial({
      color: this.currentThemeHex,
      emissive: this.currentThemeHex,
      emissiveIntensity: 0.9,
      roughness: 0.2,
      metalness: 0.8
    });

    for (let i = 0; i < 21; i++) {
      const geo = tipIndices.has(i) ? tipGeo : baseGeo;
      const mesh = new window.THREE.Mesh(geo, jointMat.clone());
      mesh.position.set(0, -10, 0);
      this.scene.add(mesh);
      this.jointMeshes.push(mesh);
    }

    // Create 23 bone connecting lines
    const lineMat = new window.THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.6
    });

    for (let i = 0; i < this.CONNECTIONS.length; i++) {
      const geo = new window.THREE.BufferGeometry().setFromPoints([
        new window.THREE.Vector3(0, 0, 0),
        new window.THREE.Vector3(0, 0, 0)
      ]);
      const line = new window.THREE.Line(geo, lineMat.clone());
      this.scene.add(line);
      this.boneLines.push(line);
    }

    // Ambient floating spatial particles
    this._createParticleField();

    const animate = () => {
      requestAnimationFrame(animate);
      if (this.particles && !this.prefersReducedMotion) {
        this.particles.rotation.y += 0.0008;
      }
      this.renderer.render(this.scene, this.camera);
    };
    animate();

    window.addEventListener("resize", () => this._handleResize());
    console.log("✓ Three.js 3D Spatial Holographic Hand initialized");
  }

  _createParticleField() {
    const particleCount = 160;
    const geometry = new window.THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);

    for (let i = 0; i < particleCount * 3; i += 3) {
      positions[i] = (Math.random() - 0.5) * 6;
      positions[i + 1] = (Math.random() - 0.5) * 6;
      positions[i + 2] = (Math.random() - 0.5) * 6;
    }

    geometry.setAttribute("position", new window.THREE.BufferAttribute(positions, 3));
    const mat = new window.THREE.PointsMaterial({
      color: 0x4facfe,
      size: 0.012,
      transparent: true,
      opacity: 0.35
    });

    this.particles = new window.THREE.Points(geometry, mat);
    this.scene.add(this.particles);
  }

  _handleResize() {
    if (!this.container || !this.renderer || !this.camera) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width <= 0 || height <= 0) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  /**
   * Updates 3D wireframe joints and connecting bones from normalized landmarks.
   */
  updateHandWireframe(landmarks) {
    if (!this.renderer || this.jointMeshes.length < 21) return;

    if (!landmarks || landmarks.length < 21) {
      this.jointMeshes.forEach(mesh => mesh.position.set(0, -10, 0));
      this.boneLines.forEach(line => {
        line.visible = false;
      });
      return;
    }

    // Center hand slightly upward in 3D space (wrist is at y=0, fingers extend negative y)
    for (let i = 0; i < 21; i++) {
      const pt = landmarks[i];
      const mesh = this.jointMeshes[i];
      mesh.position.set(-pt.x * 1.45, -pt.y * 1.45 - 0.35, -pt.z * 1.6);
    }

    for (let i = 0; i < this.CONNECTIONS.length; i++) {
      const [a, b] = this.CONNECTIONS[i];
      const line = this.boneLines[i];
      line.visible = true;

      const pA = this.jointMeshes[a].position;
      const pB = this.jointMeshes[b].position;

      const positions = line.geometry.attributes.position.array;
      positions[0] = pA.x;
      positions[1] = pA.y;
      positions[2] = pA.z;
      positions[3] = pB.x;
      positions[4] = pB.y;
      positions[5] = pB.z;

      line.geometry.attributes.position.needsUpdate = true;
    }
  }

  /**
   * Modulates calibration halo brightness during Open Palm hold.
   */
  setCalibrationProgress(progress) {
    if (!this.calibrationRing) return;
    const clamped = Math.max(0, Math.min(1, progress));
    this.calibrationRing.material.opacity = 0.22 + clamped * 0.65;
    const scale = 1.0 + clamped * 0.08;
    this.calibrationRing.scale.set(scale, scale, 1);
  }

  /**
   * Adapts color theme, light glow, and 3D joint materials to speech sentiment.
   */
  setSentiment(sentiment) {
    const colorHex = this.SENTIMENT_COLORS[sentiment] || this.SENTIMENT_COLORS.conversational;
    this.currentThemeHex = colorHex;

    if (this.pointLight) {
      this.pointLight.color.setHex(colorHex);
    }
    if (this.calibrationRing) {
      this.calibrationRing.material.color.setHex(colorHex);
    }

    this.jointMeshes.forEach(mesh => {
      mesh.material.color.setHex(colorHex);
      mesh.material.emissive.setHex(colorHex);
    });

    document.body.className = `theme-${sentiment}`;
  }

  /**
   * Web Audio API: Emits instantaneous acoustic confirmation chime (< 5ms).
   */
  _initAudio() {
    try {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (AudioContext) {
        this.audioCtx = new AudioContext();
      }
    } catch (e) {
      console.warn("Web Audio API not supported:", e);
    }
  }

  playGestureChime(type = "confirm") {
    if (this.isMuted) return;
    if (!this.audioCtx) this._initAudio();
    if (!this.audioCtx) return;

    if (this.audioCtx.state === "suspended") {
      this.audioCtx.resume().catch(() => {});
    }

    try {
      const now = this.audioCtx.currentTime;
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();

      osc.type = "sine";

      if (type === "urgent") {
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.exponentialRampToValueAtTime(1174, now + 0.12);
        gain.gain.setValueAtTime(0.18, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
        osc.stop(now + 0.22);
      } else {
        osc.frequency.setValueAtTime(587.33, now);
        osc.frequency.exponentialRampToValueAtTime(880, now + 0.08);
        gain.gain.setValueAtTime(0.16, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.35);
        osc.stop(now + 0.35);
      }

      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start(now);
    } catch (err) {
      console.warn("Audio chime error:", err);
    }

    this.triggerAcousticRipple();
  }

  triggerAcousticRipple() {
    if (this.prefersReducedMotion) return;
    const rippleContainer = document.getElementById("ripple-container");
    if (!rippleContainer) return;

    const wave = document.createElement("div");
    wave.className = "acoustic-shockwave";
    rippleContainer.appendChild(wave);

    setTimeout(() => {
      if (wave.parentNode) wave.parentNode.removeChild(wave);
    }, 650);
  }

  _initSpeechVoices() {
    if (!this.synth) return;
    const loadVoices = () => {
      const voices = this.synth.getVoices();
      this.preferredVoice =
        voices.find(
          v =>
            (v.name.includes("Natural") ||
              v.name.includes("Google") ||
              v.name.includes("Samantha") ||
              v.name.includes("Zira")) &&
            v.lang.startsWith("en")
        ) ||
        voices.find(v => v.lang.startsWith("en")) ||
        voices[0];
    };

    loadVoices();
    if (this.synth.onvoiceschanged !== undefined) {
      this.synth.onvoiceschanged = loadVoices;
    }
  }

  speak(text, sentiment = "conversational") {
    if (!this.synth || !text || this.isMuted) return;

    this.synth.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    if (this.preferredVoice) {
      utterance.voice = this.preferredVoice;
    }

    switch (sentiment) {
      case "urgent":
        utterance.pitch = 1.2;
        utterance.rate = 1.12;
        utterance.volume = 1.0;
        break;
      case "question":
        utterance.pitch = 1.15;
        utterance.rate = 0.96;
        utterance.volume = 0.95;
        break;
      case "affirmative":
        utterance.pitch = 1.05;
        utterance.rate = 1.0;
        utterance.volume = 0.95;
        break;
      default:
        utterance.pitch = 1.0;
        utterance.rate = 0.98;
        utterance.volume = 0.9;
        break;
    }

    const waveBars = document.querySelectorAll(".wave-bar");
    utterance.onstart = () => {
      this.isSpeaking = true;
      waveBars.forEach(b => b.classList.add("speaking"));
    };

    utterance.onend = utterance.onerror = () => {
      this.isSpeaking = false;
      waveBars.forEach(b => b.classList.remove("speaking"));
    };

    this.synth.speak(utterance);
  }
}
