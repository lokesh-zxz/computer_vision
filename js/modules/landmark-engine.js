/**
 * MODULE 1: LANDMARK EXTRACTION ENGINE
 * Ingests webcam video feeds and executes 3D skeletal tracking with:
 * - Adaptive One-Euro temporal filtering (suppresses jitter without lag)
 * - Aspect-ratio-corrected isotropic 3D wrist-origin normalization
 * - Real-time palm scale baseline & kinematic energy extraction
 */

class OneEuroFilter {
  constructor(minCutoff = 1.6, beta = 0.04, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  setParams(minCutoff, beta = this.beta) {
    this.minCutoff = minCutoff;
    this.beta = beta;
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  _alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(x, tSec) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = tSec;
      return x;
    }

    const dt = Math.max(1 / 240, Math.min(0.1, tSec - this.tPrev));
    this.tPrev = tSec;

    const dx = (x - this.xPrev) / dt;
    const edx = this._alpha(this.dCutoff, dt) * dx + (1 - this._alpha(this.dCutoff, dt)) * this.dxPrev;
    this.dxPrev = edx;

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const a = this._alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;
    this.xPrev = xHat;
    return xHat;
  }
}

export class LandmarkExtractionEngine {
  constructor() {
    this.videoElement = null;
    this.handsDetector = null;
    this.frameLoopId = null;
    this.isSendingFrame = false;
    this.isTracking = false;
    this.onFrameCallback = null;
    this.lastError = null;
    this.activeDeviceId = null;
    this.availableCameras = [];

    // Previous frame landmark state for instantaneous velocity calculation
    this.previousLandmarks = null;
    this.previousTimestamp = 0;
    this.fpsCounter = 0;
    this.currentFps = 0;
    this.lastFpsUpdate = performance.now();

    // Adaptive One-Euro filters for all 21 (x, y, z) joints
    this.filterMinCutoff = 1.6;
    this.filterBeta = 0.05;
    this.filters = this._createFilterBank();

    // Landmark connection topology (MediaPipe 21 joints)
    this.HAND_CONNECTIONS = [
      [0, 1], [1, 2], [2, 3], [3, 4],           // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],           // Index
      [0, 9], [9, 10], [10, 11], [11, 12],      // Middle
      [0, 13], [13, 14], [14, 15], [15, 16],    // Ring
      [0, 17], [17, 18], [18, 19], [19, 20],    // Pinky
      [5, 9], [9, 13], [13, 17]                 // Palm base cross-links
    ];
  }

  _createFilterBank() {
    return Array.from({ length: 21 }, () => ({
      x: new OneEuroFilter(this.filterMinCutoff, this.filterBeta),
      y: new OneEuroFilter(this.filterMinCutoff, this.filterBeta),
      z: new OneEuroFilter(this.filterMinCutoff, this.filterBeta)
    }));
  }

  _resetFilterBank() {
    this.filters.forEach(f => {
      f.x.reset();
      f.y.reset();
      f.z.reset();
    });
  }

  /**
   * Updates filter cutoff parameters from calibration noise floor measurements.
   */
  setSmoothingParams(minCutoff, beta = 0.05) {
    this.filterMinCutoff = Math.max(0.6, Math.min(4.0, minCutoff));
    this.filterBeta = Math.max(0.01, Math.min(0.2, beta));
    this.filters.forEach(f => {
      f.x.setParams(this.filterMinCutoff, this.filterBeta);
      f.y.setParams(this.filterMinCutoff, this.filterBeta);
      f.z.setParams(this.filterMinCutoff, this.filterBeta);
    });
  }

  /**
   * Initializes MediaPipe Hands detector with CDN assets.
   */
  async initialize(videoElement, onFrameCallback) {
    this.videoElement = videoElement;
    this.onFrameCallback = onFrameCallback;

    if (typeof window.Hands === 'undefined') {
      console.warn("MediaPipe Hands CDN script not yet loaded; waiting...");
      await this._waitForScript();
    }

    if (typeof window.Hands === 'undefined') {
      this.lastError = "MediaPipe Hands library unavailable (offline or blocked CDN).";
      return false;
    }

    try {
      this.handsDetector = new window.Hands({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
      });

      this.handsDetector.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.68,
        minTrackingConfidence: 0.65
      });

      this.handsDetector.onResults((results) => this._processResults(results));
      console.log("✓ Landmark Extraction Engine initialized (WASM SIMD)");
      return true;
    } catch (err) {
      this.lastError = err?.message || "Failed to initialize MediaPipe Hands";
      console.error("Failed to initialize MediaPipe Hands:", err);
      return false;
    }
  }

  /**
   * Lists all videoinput devices visible to the browser.
   */
  async getVideoInputDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      this.availableCameras = [];
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      this.availableCameras = devices.filter(d => d.kind === "videoinput");
      return this.availableCameras;
    } catch {
      this.availableCameras = [];
      return [];
    }
  }

  /**
   * Opens a camera stream using a resilient multi-tier fallback chain
   * so Windows laptop webcams never fail on rigid facingMode or resolution constraints.
   */
  async _acquireCameraStream(preferredDeviceId = null) {
    const attempts = [];

    if (preferredDeviceId) {
      attempts.push({
        video: { deviceId: { exact: preferredDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      attempts.push({
        video: { deviceId: { exact: preferredDeviceId } },
        audio: false
      });
    } else {
      // Avoid facingMode: "user" on desktop/laptop UVC cameras because Windows drivers frequently throw NotFoundError
      attempts.push({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      attempts.push({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      attempts.push({ video: true, audio: false });
    }

    let lastErr = null;
    for (const constraints of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastErr = err;
        // If permission was explicitly denied, do not retry further
        if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
          throw err;
        }
      }
    }

    // Tier 4: Enumerate every videoinput device and try non-IR RGB cameras first
    const devices = await this.getVideoInputDevices();
    if (devices.length > 0) {
      const sorted = [...devices].sort((a, b) => {
        const aIsIr = /\bir\b|infrared|depth|hello/i.test(a.label || "");
        const bIsIr = /\bir\b|infrared|depth|hello/i.test(b.label || "");
        return Number(aIsIr) - Number(bIsIr);
      });

      for (const dev of sorted) {
        if (!dev.deviceId) continue;
        try {
          return await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { exact: dev.deviceId } },
            audio: false
          });
        } catch (err) {
          lastErr = err;
        }
      }
    }

    throw lastErr || new Error("No laptop camera device could be opened.");
  }

  /**
   * Formats camera errors into clear, actionable guidance for Windows laptop users.
   */
  _formatCameraError(err, deviceCount) {
    const name = err?.name || "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return "Camera permission blocked. Allow camera access in browser site settings and click Start Camera.";
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      return "Laptop camera is busy in another app (Zoom, Teams, Camera). Close it and retry.";
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError" || deviceCount === 0) {
      return "No laptop camera detected. Check Windows Settings > Privacy & Security > Camera or your keyboard camera shutter key (F8/Fn).";
    }
    return err?.message || "Unable to start laptop camera.";
  }

  /**
   * Starts video stream from user webcam (single exclusive stream, no double-open).
   */
  async startCamera(preferredDeviceId = null) {
    if (!this.videoElement) throw new Error("Video element not set");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.lastError = "Camera API requires localhost or HTTPS in this browser.";
      return false;
    }

    // Release any existing stream before opening a new one
    this.stopCamera();

    try {
      const stream = await this._acquireCameraStream(preferredDeviceId || this.activeDeviceId);
      const videoTrack = stream.getVideoTracks()[0];
      if (videoTrack) {
        const settings = videoTrack.getSettings ? videoTrack.getSettings() : {};
        this.activeDeviceId = settings.deviceId || preferredDeviceId || null;
      }

      // Refresh device labels now that permission/stream is active
      await this.getVideoInputDevices();

      this.lastError = null;
      this.videoElement.srcObject = stream;
      await new Promise((resolve) => {
        if (this.videoElement.readyState >= 1) {
          this.videoElement.play().catch(() => {});
          resolve(true);
          return;
        }
        this.videoElement.onloadedmetadata = () => {
          this.videoElement.play().catch(() => {});
          resolve(true);
        };
      });

      this._resetFilterBank();
      this.previousLandmarks = null;
      this.previousTimestamp = 0;
      this.isTracking = true;
      this._runFrameLoop();

      return true;
    } catch (err) {
      const devices = await this.getVideoInputDevices();
      this.lastError = this._formatCameraError(err, devices.length);
      console.warn("Camera access failed:", err?.name, err?.message, "devices:", devices.length);
      return false;
    }
  }

  /**
   * Runs the real MediaPipe Hands CV pipeline on an uploaded video file
   * when no physical webcam is attached.
   */
  async startVideoFile(file) {
    if (!this.videoElement || !file) return false;
    this.stopCamera();

    try {
      const url = URL.createObjectURL(file);
      this.videoElement.loop = true;
      this.videoElement.muted = true;
      this.videoElement.src = url;

      await new Promise((resolve, reject) => {
        this.videoElement.onloadedmetadata = () => {
          this.videoElement.play().catch(() => {});
          resolve(true);
        };
        this.videoElement.onerror = () => reject(new Error("Unsupported or unreadable video file."));
      });

      this.lastError = null;
      this._resetFilterBank();
      this.previousLandmarks = null;
      this.previousTimestamp = 0;
      this.isTracking = true;
      this._runFrameLoop();
      return true;
    } catch (err) {
      this.lastError = err?.message || "Failed to load video file.";
      return false;
    }
  }

  stopCamera() {
    this.isTracking = false;
    this.isSendingFrame = false;
    if (this.frameLoopId !== null) {
      cancelAnimationFrame(this.frameLoopId);
      this.frameLoopId = null;
    }
    if (this.videoElement && this.videoElement.srcObject && typeof this.videoElement.srcObject.getTracks === "function") {
      const tracks = this.videoElement.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      this.videoElement.srcObject = null;
    }
    if (this.videoElement && this.videoElement.src) {
      if (this.videoElement.src.startsWith("blob:")) {
        URL.revokeObjectURL(this.videoElement.src);
      }
      this.videoElement.removeAttribute("src");
      this.videoElement.load();
    }
    this._resetFilterBank();
    this.previousLandmarks = null;
  }

  _runFrameLoop() {
    const loop = async () => {
      if (!this.isTracking) return;
      if (this.videoElement.readyState >= 2 && this.handsDetector && !this.isSendingFrame) {
        this.isSendingFrame = true;
        try {
          await this.handsDetector.send({ image: this.videoElement });
        } catch (err) {
          console.warn("MediaPipe frame inference error:", err);
        } finally {
          this.isSendingFrame = false;
        }
      }
      if (this.isTracking) {
        this.frameLoopId = requestAnimationFrame(loop);
      }
    };
    this.frameLoopId = requestAnimationFrame(loop);
  }

  /**
   * Processes raw landmark points, applies One-Euro filtering and isotropic normalization.
   */
  _processResults(results) {
    const now = performance.now();
    this.fpsCounter++;
    if (now - this.lastFpsUpdate >= 1000) {
      this.currentFps = this.fpsCounter;
      this.fpsCounter = 0;
      this.lastFpsUpdate = now;
    }

    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
      if (this.onFrameCallback) {
        this.onFrameCallback({
          hasHand: false,
          rawLandmarks: null,
          normalizedLandmarks: null,
          velocities: null,
          motionEnergy: 0,
          palmScale: 0,
          fps: this.currentFps || 60
        });
      }
      this.previousLandmarks = null;
      this._resetFilterBank();
      return;
    }

    const raw = results.multiHandLandmarks[0];
    const tSec = now / 1000;
    const dt = this.previousTimestamp > 0 ? Math.max(0.004, (now - this.previousTimestamp) / 1000) : 0.016;
    this.previousTimestamp = now;

    // 1. Apply One-Euro filter to raw image-space landmarks
    const smoothedRaw = raw.map((pt, idx) => ({
      x: this.filters[idx].x.filter(pt.x, tSec),
      y: this.filters[idx].y.filter(pt.y, tSec),
      z: this.filters[idx].z.filter(pt.z || 0, tSec)
    }));

    // 2. Aspect-ratio-corrected isotropic 3D normalization
    const aspect = (this.videoElement && this.videoElement.videoWidth && this.videoElement.videoHeight)
      ? (this.videoElement.videoWidth / this.videoElement.videoHeight)
      : (4 / 3);

    const { normalized, palmScale } = this.normalizeLandmarks(smoothedRaw, aspect);

    // 3. Instantaneous smoothed joint velocities & calibrated motion energy
    const { velocities, motionEnergy } = this.computeKinematics(normalized, dt);
    this.previousLandmarks = normalized;

    if (this.onFrameCallback) {
      this.onFrameCallback({
        hasHand: true,
        rawLandmarks: smoothedRaw,
        normalizedLandmarks: normalized,
        velocities,
        motionEnergy,
        palmScale,
        handedness: results.multiHandedness ? results.multiHandedness[0]?.label : "Right",
        fps: this.currentFps || 60
      });
    }
  }

  /**
   * Isotropic Spatial Normalization:
   * Corrects X for camera aspect ratio, translates to wrist origin (joint 0),
   * computes palm scale (wrist -> middle MCP) and max bounding radius,
   * and scales all 21 points into unit-sphere invariant coordinates [-1, 1].
   */
  normalizeLandmarks(landmarks, aspectRatio = 1.0) {
    const wrist = landmarks[0];
    const centered = [];
    let maxDist = 0.0001;

    for (let i = 0; i < landmarks.length; i++) {
      const pt = landmarks[i];
      const cx = (pt.x - wrist.x) * aspectRatio;
      const cy = pt.y - wrist.y;
      const cz = ((pt.z || 0) - (wrist.z || 0)) * aspectRatio;

      const dist = Math.sqrt(cx * cx + cy * cy + cz * cz);
      if (dist > maxDist) maxDist = dist;

      centered.push({ x: cx, y: cy, z: cz });
    }

    // Palm reference scale in aspect-corrected image space (wrist 0 to middle MCP 9)
    const midMcp = centered[9] || { x: 0, y: 0, z: 0 };
    const palmScale = Math.sqrt(midMcp.x * midMcp.x + midMcp.y * midMcp.y + midMcp.z * midMcp.z);

    const normalized = centered.map(pt => ({
      x: pt.x / maxDist,
      y: pt.y / maxDist,
      z: pt.z / maxDist
    }));

    return { normalized, palmScale };
  }

  /**
   * Calculates joint velocities and normalized kinematic motion energy [0..1+].
   */
  computeKinematics(currLandmarks, dt) {
    if (!this.previousLandmarks || dt <= 0) {
      return {
        velocities: currLandmarks.map(() => ({ vx: 0, vy: 0, vz: 0, mag: 0 })),
        motionEnergy: 0
      };
    }

    let totalVelocityMag = 0;
    const velocities = [];

    for (let i = 0; i < currLandmarks.length; i++) {
      const curr = currLandmarks[i];
      const prev = this.previousLandmarks[i];

      const vx = (curr.x - prev.x) / dt;
      const vy = (curr.y - prev.y) / dt;
      const vz = (curr.z - prev.z) / dt;
      const mag = Math.sqrt(vx * vx + vy * vy + vz * vz);

      totalVelocityMag += mag;
      velocities.push({ vx, vy, vz, mag });
    }

    // Scale average normalized velocity (units/sec) into a consistent [0..1] energy metric
    const avgSpeed = totalVelocityMag / currLandmarks.length;
    const motionEnergy = Math.min(1.0, avgSpeed / 6.0);
    return { velocities, motionEnergy };
  }

  _waitForScript() {
    return new Promise((resolve) => {
      const check = setInterval(() => {
        if (typeof window.Hands !== 'undefined') {
          clearInterval(check);
          resolve();
        }
      }, 100);
      setTimeout(() => {
        clearInterval(check);
        resolve();
      }, 5000);
    });
  }
}
