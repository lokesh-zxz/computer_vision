/**
 * ANTIGRAVITY MASTER APPLICATION CONTROLLER
 * Integrates all 5 CV/NLP/Spatial UI modules into a unified pipeline:
 * 1. LandmarkExtractionEngine (MediaPipe Hands + One-Euro filter + Isotropic 3D norm)
 * 2. StaticRecognitionEngine (Rotation-invariant 3D angles + statistical calibration)
 * 3. DynamicSequenceEngine (Sliding window swipes, wave excursion & palm-scale depth)
 * 4. ArbiterLogicController (Release-gated Bayesian arbiter + 1500ms hold latch)
 * 5. SpatialUIEngine (Three.js 3D wireframe, Web Audio chime & adaptive TTS)
 */

import { LandmarkExtractionEngine } from './modules/landmark-engine.js';
import { StaticRecognitionEngine } from './modules/static-engine.js';
import { DynamicSequenceEngine } from './modules/dynamic-engine.js';
import { ArbiterLogicController } from './modules/arbiter-logic.js';
import { SpatialUIEngine } from './modules/spatial-ui.js';

class AntigravityApp {
  constructor() {
    this.landmarkEngine = new LandmarkExtractionEngine();
    this.staticEngine = new StaticRecognitionEngine();
    this.dynamicEngine = new DynamicSequenceEngine();
    this.arbiter = new ArbiterLogicController();
    this.spatialUI = null;

    // Simulation / Synthetic Hand State
    this.isSimulationMode = false;
    this.simRafId = null;
    this.simulatedTime = 0;
    this.activeSimGesture = "PEACE_V"; // Start demo on a clean static posture instead of auto-calibrating endlessly
    this.prevSimLandmarks = null;

    // Manual 1.5s Calibration Wizard sampling state
    this.isManualCalibrating = false;
    this.manualCalibStart = 0;
    this.manualCalibSamples = [];
    this.toastTimer = null;

    // DOM Elements
    this.videoElement = document.getElementById("webcam-video");
    this.canvas2D = document.getElementById("canvas-2d-overlay");
    this.ctx2D = this.canvas2D ? this.canvas2D.getContext("2d") : null;
    this.threeContainer = document.getElementById("three-canvas-container");

    // HUD & Status Elements
    this.systemStatusDot = document.getElementById("system-status-dot");
    this.systemStatusText = document.getElementById("hud-system-status");
    this.pipBadge = document.getElementById("pip-mode-badge");
    this.fpsDisplay = document.getElementById("hud-fps");
    this.latencyDisplay = document.getElementById("hud-latency");
    this.gestureNameDisplay = document.getElementById("active-gesture-name");
    this.gestureSubtitleDisplay = document.getElementById("active-gesture-subtitle");
    this.gestureIconDisplay = document.getElementById("active-gesture-icon");
    this.confidenceFill = document.getElementById("confidence-fill-bar");
    this.confidenceText = document.getElementById("confidence-percentage");
    this.transcriptionDisplay = document.getElementById("speech-transcription");
    this.sentimentBadge = document.getElementById("sentiment-badge");
    this.motionBarFill = document.getElementById("motion-energy-fill");
    this.motionEnergyVal = document.getElementById("motion-energy-val");
    this.historyContainer = document.getElementById("history-list");
    this.holdProgressRing = document.getElementById("calibrate-progress-ring");
    this.calibHoldPct = document.getElementById("calibration-hold-pct");
    this.calibStatusChip = document.getElementById("calib-status-chip");
    this.toastEl = document.getElementById("viewport-toast");

    // Buttons & Modal
    this.btnCam = document.getElementById("btn-toggle-cam");
    this.btnCamLabel = document.getElementById("btn-cam-label");
    this.cameraSelect = document.getElementById("camera-device-select");
    this.btnSim = document.getElementById("btn-toggle-sim");
    this.btnSimLabel = document.getElementById("btn-sim-label");
    this.modalCalibrate = document.getElementById("modal-calibration");
    this.modalProgressBar = document.getElementById("modal-calib-progress-bar");
    this.modalProgressText = document.getElementById("modal-calib-progress-text");
    this.modalStepLabel = document.getElementById("modal-calib-step-label");
    this.modalInstruction = document.getElementById("modal-calib-instruction");
  }

  async init() {
    console.log("Initializing Multimodal CV Gesture Recognition System...");

    this.spatialUI = new SpatialUIEngine(this.threeContainer);
    this.spatialUI.initThreeScene();

    // Apply saved calibration profile if available
    this._applyCalibrationProfile(this.staticEngine.getCalibrationProfile(), false);

    this._wireArbiterCallbacks();
    this._wireUIControls();

    const initialized = await this.landmarkEngine.initialize(
      this.videoElement,
      (frameData) => this._onVideoFrame(frameData)
    );

    if (initialized) {
      const preferredId = this.cameraSelect ? this.cameraSelect.value || null : null;
      const cameraStarted = await this.landmarkEngine.startCamera(preferredId);
      await this._refreshCameraSelector();
      if (cameraStarted) {
        this._setSensorModeUI("live");
        this._showToast("Live laptop webcam active. Hold Open Palm 1.5s to calibrate.");
        return;
      }
    }

    // Graceful fallback when webcam is unavailable or permission denied
    console.warn("Webcam unavailable; activating Interactive Demo Mode:", this.landmarkEngine.lastError);
    await this._refreshCameraSelector();
    this.activateSimulationMode(true);
    this._showToast(this.landmarkEngine.lastError || "Webcam unavailable — Demo Mode active. Click Start Camera anytime.");
  }

  /**
   * Populates the laptop/USB camera dropdown from MediaDevices.enumerateDevices().
   */
  async _refreshCameraSelector() {
    if (!this.cameraSelect) return;
    const devices = await this.landmarkEngine.getVideoInputDevices();
    const prevValue = this.landmarkEngine.activeDeviceId || this.cameraSelect.value;

    this.cameraSelect.innerHTML = "";
    if (devices.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No Camera Detected";
      this.cameraSelect.appendChild(opt);
      return;
    }

    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "Auto Laptop Camera";
    this.cameraSelect.appendChild(autoOpt);

    devices.forEach((dev, idx) => {
      const opt = document.createElement("option");
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Camera ${idx + 1}`;
      if (prevValue && dev.deviceId === prevValue) {
        opt.selected = true;
      }
      this.cameraSelect.appendChild(opt);
    });
  }

  /**
   * Synchronizes top HUD, PIP badge, and footer buttons with active sensor mode.
   */
  _setSensorModeUI(mode) {
    if (mode === "live") {
      if (this.systemStatusDot) this.systemStatusDot.classList.remove("sim");
      if (this.systemStatusText) this.systemStatusText.textContent = "LIVE WEBCAM";
      if (this.pipBadge) this.pipBadge.textContent = "LIVE WEBCAM";
      if (this.btnCam) {
        this.btnCam.classList.add("active");
        this.btnCam.classList.remove("primary");
      }
      if (this.btnCamLabel) this.btnCamLabel.textContent = "Stop Camera";
      if (this.btnSim) this.btnSim.classList.remove("active");
      if (this.btnSimLabel) this.btnSimLabel.textContent = "Interactive Demo Mode";
    } else if (mode === "video") {
      if (this.systemStatusDot) this.systemStatusDot.classList.remove("sim");
      if (this.systemStatusText) this.systemStatusText.textContent = "VIDEO CV FEED";
      if (this.pipBadge) this.pipBadge.textContent = "VIDEO FILE CV";
      if (this.btnCam) {
        this.btnCam.classList.add("active");
        this.btnCam.classList.remove("primary");
      }
      if (this.btnCamLabel) this.btnCamLabel.textContent = "Stop Feed";
      if (this.btnSim) this.btnSim.classList.remove("active");
      if (this.btnSimLabel) this.btnSimLabel.textContent = "Interactive Demo Mode";
    } else if (mode === "sim") {
      if (this.systemStatusDot) this.systemStatusDot.classList.add("sim");
      if (this.systemStatusText) this.systemStatusText.textContent = "DEMO SIMULATION";
      if (this.pipBadge) this.pipBadge.textContent = "DEMO SIMULATION";
      if (this.btnCam) {
        this.btnCam.classList.remove("active");
        this.btnCam.classList.add("primary");
      }
      if (this.btnCamLabel) this.btnCamLabel.textContent = "Start Camera";
      if (this.btnSim) this.btnSim.classList.add("active");
      if (this.btnSimLabel) this.btnSimLabel.textContent = "Exit Demo Mode";
    } else {
      if (this.systemStatusDot) this.systemStatusDot.classList.add("sim");
      if (this.systemStatusText) this.systemStatusText.textContent = "STANDBY";
      if (this.pipBadge) this.pipBadge.textContent = "SENSOR IDLE";
      if (this.btnCam) {
        this.btnCam.classList.remove("active");
        this.btnCam.classList.add("primary");
      }
      if (this.btnCamLabel) this.btnCamLabel.textContent = "Start Camera";
      if (this.btnSim) this.btnSim.classList.remove("active");
      if (this.btnSimLabel) this.btnSimLabel.textContent = "Interactive Demo Mode";
    }
  }

  /**
   * High-speed per-frame CV processing loop.
   */
  _onVideoFrame(frameData) {
    const frameStart = performance.now();

    this._draw2DOverlay(frameData.rawLandmarks);

    if (this.fpsDisplay) {
      this.fpsDisplay.textContent = `${frameData.fps || 60} FPS`;
    }

    const energyPct = Math.min(100, Math.round((frameData.motionEnergy || 0) * 180));
    if (this.motionBarFill) {
      this.motionBarFill.style.width = `${energyPct}%`;
    }
    if (this.motionEnergyVal) {
      this.motionEnergyVal.textContent =
        energyPct > 45 ? "High" : energyPct > 12 ? "Active" : "Steady";
    }

    this.spatialUI.updateHandWireframe(frameData.normalizedLandmarks);

    if (!frameData.hasHand) {
      this.arbiter.resetIdle();
      this._updateHUDIdleState();
      return;
    }

    this._updateTelemetryPanel(frameData.normalizedLandmarks);

    // Module 2: Static Classification
    const staticResult = this.staticEngine.classify(frameData.normalizedLandmarks);

    // Module 3: Dynamic Trajectory Classification
    const dynamicResult = this.dynamicEngine.processFrame(frameData);

    // If modal "Capture Baseline" is actively sampling, feed frames into it
    if (this.isManualCalibrating) {
      this._stepManualCalibration(frameData);
    }

    // Module 4: Release-Gated Bayesian Arbiter
    this.arbiter.evaluate(staticResult, dynamicResult, frameData.motionEnergy, {
      normalizedLandmarks: frameData.normalizedLandmarks,
      palmScale: frameData.palmScale
    });

    // Display active posture preview
    const previewCandidate =
      dynamicResult ||
      (staticResult && staticResult.token !== "UNKNOWN" ? staticResult : null);

    if (previewCandidate) {
      this._updateGestureHUD(previewCandidate);
    } else if (staticResult) {
      this._updateGestureHUD(staticResult);
    }

    const totalLatency = (performance.now() - frameStart).toFixed(1);
    if (this.latencyDisplay) {
      this.latencyDisplay.textContent = `${totalLatency} ms`;
    }
  }

  _wireArbiterCallbacks() {
    this.arbiter.onGestureRegistered = (gesture) => {
      this.spatialUI.playGestureChime(gesture.category === "urgent" ? "urgent" : "confirm");
      this._highlightGuideItem(gesture.token);
    };

    this.arbiter.onSentenceReady = (nlpOutput) => {
      if (this.transcriptionDisplay) {
        this.transcriptionDisplay.textContent = `"${nlpOutput.sentence}"`;
      }
      if (this.sentimentBadge) {
        this.sentimentBadge.textContent = nlpOutput.sentiment.toUpperCase();
      }

      this.spatialUI.setSentiment(nlpOutput.sentiment);

      if (!nlpOutput.silent) {
        this.spatialUI.speak(nlpOutput.sentence, nlpOutput.sentiment);
        this._addHistoryItem(nlpOutput.sentence);
      }
    };

    this.arbiter.onCalibrationSamplesReady = (samples) => {
      const profile = this.staticEngine.calibrateFromSamples(samples);
      this._applyCalibrationProfile(profile, true);
    };

    this.arbiter.onTouchlessAction = (action) => {
      if (action === "CALIBRATE_BASELINE") {
        this._triggerCalibrationComplete();
      } else if (action === "CLEAR_BUFFER") {
        this._flashCommandCard("card-clear");
        this._showToast("Phrase buffer cleared via Swipe Left.");
      } else if (action === "SPEAK_NOW") {
        this._flashCommandCard("card-speak");
        this._showToast("Vocalized accumulated phrase via Swipe Right.");
      }
    };

    this.arbiter.onHoldProgress = (gestureToken, progress) => {
      if (gestureToken === "OPEN_PALM") {
        if (this.holdProgressRing) {
          const offset = 88 - 88 * progress;
          this.holdProgressRing.style.strokeDashoffset = offset;
        }
        if (this.calibHoldPct) {
          this.calibHoldPct.textContent = progress > 0.02 ? `${Math.round(progress * 100)}%` : "Ready";
        }
        this.spatialUI.setCalibrationProgress(progress);

        // Mirror hold progress in modal if open and not manually sampling
        if (!this.isManualCalibrating && this.modalCalibrate?.classList.contains("open") && progress > 0) {
          const pct = Math.round(progress * 100);
          if (this.modalProgressBar) this.modalProgressBar.style.width = `${pct}%`;
          if (this.modalProgressText) this.modalProgressText.textContent = `${pct}%`;
        }
      }
    };
  }

  _applyCalibrationProfile(profile, notify = false) {
    if (!profile) return;

    // Push calibrated noise floor & smoothing params back into CV engines
    this.landmarkEngine.setSmoothingParams(profile.recommendedMinCutoff || 1.6, 0.05);
    this.dynamicEngine.setNoiseFloor(profile.noiseFloor || 0.008);

    // Update calibration badge in top HUD
    if (this.calibStatusChip) {
      this.calibStatusChip.textContent = profile.isCalibrated ? "CALIBRATED" : "DEFAULT";
      this.calibStatusChip.classList.toggle("calibrated", Boolean(profile.isCalibrated));
    }

    // Update modal metric cells
    const setVal = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    setVal("calib-val-ext", Number(profile.extensionRatio).toFixed(2));
    setVal("calib-val-pinch", Number(profile.pinchThreshold).toFixed(2));
    setVal("calib-val-noise", Number(profile.noiseFloor).toFixed(4));
    setVal("calib-val-cutoff", Number(profile.recommendedMinCutoff).toFixed(2));

    if (notify) {
      if (this.modalStepLabel) this.modalStepLabel.textContent = "STEP 2 OF 2: CALIBRATION APPLIED";
      if (this.modalInstruction) {
        this.modalInstruction.textContent =
          `Baseline locked (${profile.sampleCount || 30} frames). Noise floor σ=${Number(profile.noiseFloor).toFixed(4)}, cutoff ${Number(profile.recommendedMinCutoff).toFixed(2)} Hz.`;
      }
      if (this.modalProgressBar) this.modalProgressBar.style.width = "100%";
      if (this.modalProgressText) this.modalProgressText.textContent = "100%";
    }
  }

  _stepManualCalibration(frameData) {
    const elapsed = performance.now() - this.manualCalibStart;
    const duration = 1500;
    const progress = Math.min(1, elapsed / duration);

    if (frameData.normalizedLandmarks) {
      this.manualCalibSamples.push({
        landmarks: frameData.normalizedLandmarks,
        palmScale: frameData.palmScale || 0.18
      });
    }

    const pct = Math.round(progress * 100);
    if (this.modalProgressBar) this.modalProgressBar.style.width = `${pct}%`;
    if (this.modalProgressText) this.modalProgressText.textContent = `${pct}%`;

    if (elapsed >= duration) {
      this.isManualCalibrating = false;
      const profile = this.staticEngine.calibrateFromSamples(this.manualCalibSamples);
      this.manualCalibSamples = [];
      this._applyCalibrationProfile(profile, true);
      this._triggerCalibrationComplete();
    }
  }

  _draw2DOverlay(rawLandmarks) {
    if (!this.ctx2D || !this.canvas2D) return;
    this.ctx2D.clearRect(0, 0, this.canvas2D.width, this.canvas2D.height);

    if (!rawLandmarks || rawLandmarks.length < 21) return;

    const w = this.canvas2D.width;
    const h = this.canvas2D.height;

    this.ctx2D.strokeStyle = "rgba(0, 242, 254, 0.78)";
    this.ctx2D.lineWidth = 2;

    this.landmarkEngine.HAND_CONNECTIONS.forEach(([a, b]) => {
      const pa = rawLandmarks[a];
      const pb = rawLandmarks[b];
      this.ctx2D.beginPath();
      this.ctx2D.moveTo(pa.x * w, pa.y * h);
      this.ctx2D.lineTo(pb.x * w, pb.y * h);
      this.ctx2D.stroke();
    });

    this.ctx2D.fillStyle = "#ffffff";
    rawLandmarks.forEach(pt => {
      this.ctx2D.beginPath();
      this.ctx2D.arc(pt.x * w, pt.y * h, 2.6, 0, Math.PI * 2);
      this.ctx2D.fill();
    });
  }

  _updateTelemetryPanel(lm) {
    if (!lm || lm.length < 21) return;
    const wrist = lm[0];
    const indexTip = lm[8];

    const wristCoords = document.getElementById("wrist-coords");
    if (wristCoords) {
      wristCoords.textContent = `${wrist.x.toFixed(2)}, ${wrist.y.toFixed(2)}, ${wrist.z.toFixed(2)}`;
    }

    const indexCoords = document.getElementById("index-coords");
    if (indexCoords) {
      indexCoords.textContent = `${indexTip.x.toFixed(2)}, ${indexTip.y.toFixed(2)}, ${indexTip.z.toFixed(2)}`;
    }
  }

  _updateGestureHUD(candidate) {
    if (this.gestureNameDisplay) {
      this.gestureNameDisplay.textContent = candidate.name || candidate.postureName || "Tracking...";
    }
    if (this.gestureSubtitleDisplay) {
      this.gestureSubtitleDisplay.textContent =
        candidate.token === "OPEN_PALM" ? "CALIBRATION POSTURE" : "REGISTERED GESTURE";
    }
    if (this.gestureIconDisplay) {
      this.gestureIconDisplay.textContent = candidate.icon || "✋";
    }
    const confPct = Math.round((candidate.confidence || 0.9) * 100);
    if (this.confidenceFill) {
      this.confidenceFill.style.width = `${confPct}%`;
    }
    if (this.confidenceText) {
      this.confidenceText.textContent = `${confPct}%`;
    }
  }

  _updateHUDIdleState() {
    if (this.gestureNameDisplay) this.gestureNameDisplay.textContent = "Awaiting Hand Gesture...";
    if (this.gestureSubtitleDisplay) this.gestureSubtitleDisplay.textContent = "REGISTERED GESTURE";
    if (this.gestureIconDisplay) this.gestureIconDisplay.textContent = "✋";
    if (this.confidenceFill) this.confidenceFill.style.width = "0%";
    if (this.confidenceText) this.confidenceText.textContent = "--%";
  }

  _highlightGuideItem(token) {
    document.querySelectorAll(".guide-item").forEach(item => {
      if (item.getAttribute("data-token") === token) {
        item.classList.add("active");
        setTimeout(() => item.classList.remove("active"), 1000);
      }
    });
  }

  _flashCommandCard(cardId) {
    const card = document.getElementById(cardId);
    if (!card) return;
    card.classList.add("triggered");
    setTimeout(() => card.classList.remove("triggered"), 800);
  }

  _addHistoryItem(sentence) {
    if (!this.historyContainer || !sentence) return;

    const emptyState = document.getElementById("history-empty-state");
    if (emptyState) emptyState.remove();

    const item = document.createElement("div");
    item.className = "history-item";

    const textSpan = document.createElement("span");
    textSpan.className = "history-text";
    textSpan.textContent = sentence;

    const timeSpan = document.createElement("span");
    timeSpan.className = "history-time tabular";
    timeSpan.textContent = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit'
    });

    item.appendChild(textSpan);
    item.appendChild(timeSpan);
    this.historyContainer.prepend(item);

    // Keep transcript list bounded
    while (this.historyContainer.children.length > 25) {
      this.historyContainer.lastElementChild.remove();
    }
  }

  _showToast(message) {
    if (!this.toastEl) return;
    this.toastEl.textContent = message;
    this.toastEl.classList.add("visible");
    if (this.toastTimer) clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      this.toastEl.classList.remove("visible");
    }, 3600);
  }

  _triggerCalibrationComplete() {
    console.log("Touchless Calibration Complete!");
    this.spatialUI.playGestureChime("confirm");
    if (typeof window.confetti === "function" && !this.spatialUI.prefersReducedMotion) {
      window.confetti({ particleCount: 55, spread: 55, origin: { y: 0.78 } });
    }
    this._flashCommandCard("card-calibrate");
    this._showToast("Spatial CV calibration saved! Release Open Palm to continue.");
  }

  /**
   * Interactive Synthetic / Simulation Demonstration Mode.
   */
  activateSimulationMode(silent = false) {
    if (this.isSimulationMode) return;
    this.landmarkEngine.stopCamera();
    this.isSimulationMode = true;
    this.prevSimLandmarks = null;
    this._setSensorModeUI("sim");

    if (!silent) {
      this._showToast("Interactive Demo Mode active. Click any gesture on the left to test.");
    }

    const simLoop = () => {
      if (!this.isSimulationMode) return;
      this.simulatedTime += 0.028;

      const { raw, normalized } = this._generateSyntheticHand(this.activeSimGesture, this.simulatedTime);

      // Compute realistic synthetic motionEnergy matching live kinematics
      let motionEnergy = 0.025;
      if (this.prevSimLandmarks) {
        let sum = 0;
        for (let i = 0; i < normalized.length; i++) {
          const dx = normalized[i].x - this.prevSimLandmarks[i].x;
          const dy = normalized[i].y - this.prevSimLandmarks[i].y;
          const dz = normalized[i].z - this.prevSimLandmarks[i].z;
          sum += Math.sqrt(dx * dx + dy * dy + dz * dz);
        }
        motionEnergy = Math.min(1.0, (sum / normalized.length) * 10);
      }
      this.prevSimLandmarks = normalized;

      this._onVideoFrame({
        hasHand: true,
        rawLandmarks: raw,
        normalizedLandmarks: normalized,
        palmScale: 0.21,
        motionEnergy,
        fps: 60
      });

      this.simRafId = requestAnimationFrame(simLoop);
    };

    this.simRafId = requestAnimationFrame(simLoop);
  }

  stopSimulationMode() {
    this.isSimulationMode = false;
    if (this.simRafId) {
      cancelAnimationFrame(this.simRafId);
      this.simRafId = null;
    }
    this.prevSimLandmarks = null;
  }

  /**
   * Generates anatomically consistent 21-point 3D hand skeletons for every catalog posture.
   */
  _generateSyntheticHand(posture, t) {
    const breathe = Math.sin(t * 2.4) * 0.012;
    const waveOffset = posture === "WAVE_HELLO" ? Math.sin(t * 6.5) * 0.12 : 0;

    // Raw image-space origin [0..1]
    const originX = 0.5 + waveOffset;
    const originY = 0.68 + breathe;

    // Normalized 3D joint angles [Thumb, Index, Middle, Ring, Pinky]
    const postureConfigs = {
      OPEN_PALM: [0.05, 0.05, 0.05, 0.05, 0.05],
      FIST: [1.35, 1.65, 1.65, 1.65, 1.65],
      THUMBS_UP: [-0.1, 1.65, 1.65, 1.65, 1.65],
      THUMBS_DOWN: [2.8, 1.65, 1.65, 1.65, 1.65],
      PEACE_V: [1.25, 0.05, 0.05, 1.65, 1.65],
      POINTING: [1.25, 0.05, 1.65, 1.65, 1.65],
      OK_SIGN: [0.95, 1.05, 0.05, 0.05, 0.05],
      ROCK_ON: [1.25, 0.05, 1.65, 1.65, 0.05],
      WAVE_HELLO: [0.08, 0.08, 0.08, 0.08, 0.08]
    };

    const curls = postureConfigs[posture] || postureConfigs.OPEN_PALM;

    const fingerBases = [
      { x: -0.20, y: -0.22, z: 0.04, splay: -0.35 }, // Thumb
      { x: -0.14, y: -0.44, z: 0.02, splay: -0.12 }, // Index
      { x: 0.00, y: -0.48, z: 0.00, splay: 0.0 },    // Middle
      { x: 0.13, y: -0.44, z: -0.02, splay: 0.10 }, // Ring
      { x: 0.24, y: -0.36, z: -0.04, splay: 0.22 }  // Pinky
    ];

    const centered = [{ x: 0, y: 0, z: 0 }];

    fingerBases.forEach((base, fIdx) => {
      const curl = curls[fIdx];

      // Special orientation for THUMBS_DOWN so thumb points downward (+Y)
      if (fIdx === 0 && posture === "THUMBS_DOWN") {
        for (let j = 1; j <= 4; j++) {
          centered.push({
            x: base.x - j * 0.04,
            y: -0.02 + j * 0.13,
            z: base.z
          });
        }
        return;
      }

      // Special inward tuck for curled thumb across palm (FIST, POINTING, PEACE_V, ROCK_ON)
      if (fIdx === 0 && curl > 1.1) {
        for (let j = 1; j <= 4; j++) {
          centered.push({
            x: base.x + j * 0.075,
            y: base.y - j * 0.045,
            z: base.z + j * 0.03
          });
        }
        return;
      }

      // Special touch geometry for OK_SIGN (thumb tip meets index tip)
      if (posture === "OK_SIGN" && (fIdx === 0 || fIdx === 1)) {
        const target = { x: -0.13, y: -0.68, z: 0.08 };
        for (let j = 1; j <= 4; j++) {
          const frac = j / 4;
          centered.push({
            x: base.x + (target.x - base.x) * frac,
            y: base.y + (target.y - base.y) * frac,
            z: base.z + (target.z - base.z) * frac
          });
        }
        return;
      }

      const segLen = fIdx === 0 ? 0.11 : 0.12;
      let px = base.x;
      let py = base.y;
      let pz = base.z;

      for (let j = 1; j <= 4; j++) {
        if (j === 1) {
          centered.push({ x: px, y: py, z: pz });
          continue;
        }
        const angle = curl * (j - 1) * 0.65;
        px += Math.sin(base.splay) * segLen * 0.6;
        py -= Math.cos(angle) * segLen;
        pz += Math.sin(angle) * segLen;
        centered.push({ x: px, y: py, z: pz });
      }
    });

    // Scale into unit bounding sphere
    let maxDist = 0.001;
    for (const pt of centered) {
      const d = Math.sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
      if (d > maxDist) maxDist = d;
    }

    const normalized = centered.map(pt => ({
      x: pt.x / maxDist,
      y: pt.y / maxDist,
      z: pt.z / maxDist
    }));

    const raw = normalized.map(pt => ({
      x: Math.max(0.05, Math.min(0.95, originX + pt.x * 0.25)),
      y: Math.max(0.05, Math.min(0.95, originY + pt.y * 0.34)),
      z: pt.z * 0.1
    }));

    return { raw, normalized };
  }

  _wireUIControls() {
    // Watch for laptop/USB camera plug-in or privacy switch changes
    if (navigator.mediaDevices && "ondevicechange" in navigator.mediaDevices) {
      navigator.mediaDevices.addEventListener("devicechange", () => {
        this._refreshCameraSelector();
      });
    }

    // Switching camera from selector starts that specific device
    if (this.cameraSelect) {
      this.cameraSelect.addEventListener("change", async () => {
        const chosenId = this.cameraSelect.value || null;
        this.stopSimulationMode();
        const started = await this.landmarkEngine.startCamera(chosenId);
        await this._refreshCameraSelector();
        if (started) {
          this._setSensorModeUI("live");
          this._showToast("Switched camera feed.");
        } else {
          this._showToast(this.landmarkEngine.lastError || "Could not open selected camera.");
          this.activateSimulationMode(true);
        }
      });
    }

    // Camera toggle button
    if (this.btnCam) {
      this.btnCam.addEventListener("click", async () => {
        if (this.landmarkEngine.isTracking) {
          this.landmarkEngine.stopCamera();
          this._setSensorModeUI(this.isSimulationMode ? "sim" : "idle");
          this._updateHUDIdleState();
          this._showToast("Camera stopped.");
        } else {
          this.stopSimulationMode();
          const chosenId = this.cameraSelect ? this.cameraSelect.value || null : null;
          const started = await this.landmarkEngine.startCamera(chosenId);
          await this._refreshCameraSelector();
          if (started) {
            this._setSensorModeUI("live");
            this._showToast("Webcam started. Show your hand to track.");
          } else {
            this._showToast(this.landmarkEngine.lastError || "Unable to access webcam; staying in Demo Mode.");
            this.activateSimulationMode(true);
          }
        }
      });
    }

    // Video file CV upload fallback (when laptop camera hardware is unavailable)
    const btnLoadVideo = document.getElementById("btn-load-video");
    const inputVideoFile = document.getElementById("input-video-file");
    if (btnLoadVideo && inputVideoFile) {
      btnLoadVideo.addEventListener("click", () => inputVideoFile.click());
      inputVideoFile.addEventListener("change", async () => {
        const file = inputVideoFile.files && inputVideoFile.files[0];
        if (!file) return;
        this.stopSimulationMode();
        const started = await this.landmarkEngine.startVideoFile(file);
        if (started) {
          this._setSensorModeUI("video");
          this._showToast(`Tracking hands in "${file.name}".`);
        } else {
          this._showToast(this.landmarkEngine.lastError || "Could not play selected video.");
          this.activateSimulationMode(true);
        }
        inputVideoFile.value = "";
      });
    }

    // Simulation / Demo Mode toggle
    if (this.btnSim) {
      this.btnSim.addEventListener("click", () => {
        if (this.isSimulationMode) {
          this.stopSimulationMode();
          this._setSensorModeUI(this.landmarkEngine.isTracking ? "live" : "idle");
          this._updateHUDIdleState();
          this.spatialUI.updateHandWireframe(null);
        } else {
          this.activateSimulationMode();
        }
      });
    }

    // Audio chime & TTS mute toggle
    const btnMute = document.getElementById("btn-toggle-audio");
    const btnAudioLabel = document.getElementById("btn-audio-label");
    if (btnMute) {
      btnMute.addEventListener("click", () => {
        this.spatialUI.isMuted = !this.spatialUI.isMuted;
        btnMute.classList.toggle("active", !this.spatialUI.isMuted);
        btnMute.setAttribute("aria-pressed", String(!this.spatialUI.isMuted));
        if (btnAudioLabel) {
          btnAudioLabel.textContent = this.spatialUI.isMuted ? "Audio Chime Muted" : "Audio Chime Active";
        }
        if (this.spatialUI.isMuted && this.spatialUI.synth) {
          this.spatialUI.synth.cancel();
        }
      });
    }

    // Touchless action manual buttons
    const btnClear = document.getElementById("btn-clear-transcription");
    if (btnClear) {
      btnClear.addEventListener("click", () => this.arbiter.clearTokenBuffer());
    }

    const btnSpeak = document.getElementById("btn-force-speech");
    if (btnSpeak) {
      btnSpeak.addEventListener("click", () => {
        const sentence = this.arbiter.flushSentence();
        if (sentence) {
          this.spatialUI.speak(sentence, this.arbiter.currentSentiment);
          this._addHistoryItem(sentence);
        } else if (this.transcriptionDisplay && this.arbiter.lastSentence) {
          this.spatialUI.speak(this.arbiter.lastSentence, this.arbiter.currentSentiment);
        }
      });
    }

    // Interactive gesture catalog click triggers
    document.querySelectorAll(".guide-item").forEach(item => {
      item.addEventListener("click", () => {
        const token = item.getAttribute("data-token");
        if (!token) return;
        this.activeSimGesture = token;

        if (token === "OPEN_PALM") {
          this._openCalibrationModal();
          return;
        }

        const nameEl = item.querySelector(".guide-gesture-name span:last-child");
        const iconEl = item.querySelector(".guide-icon");
        this.arbiter._commitGesture({
          token,
          confidence: 0.98,
          name: nameEl ? nameEl.textContent.trim() : token,
          icon: iconEl ? iconEl.textContent.trim() : "✋",
          mode: "manual-test",
          category: token === "FIST" || token === "THUMBS_DOWN" ? "urgent" : "conversational"
        });
      });
    });

    // Calibration Wizard Modal
    const btnCalibrate = document.getElementById("btn-open-calibration");
    const btnCloseModal = document.getElementById("btn-close-modal");
    const btnXModal = document.getElementById("btn-x-modal");
    const btnRunCalib = document.getElementById("btn-run-calibration");
    const btnResetCalib = document.getElementById("btn-reset-calibration");

    if (btnCalibrate) {
      btnCalibrate.addEventListener("click", () => this._openCalibrationModal());
    }

    const closeModal = () => {
      this.isManualCalibrating = false;
      this.manualCalibSamples = [];
      if (this.modalCalibrate) this.modalCalibrate.classList.remove("open");
      if (btnCalibrate) btnCalibrate.focus();
    };

    if (btnCloseModal) btnCloseModal.addEventListener("click", closeModal);
    if (btnXModal) btnXModal.addEventListener("click", closeModal);
    if (this.modalCalibrate) {
      this.modalCalibrate.addEventListener("click", (e) => {
        if (e.target === this.modalCalibrate) closeModal();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && this.modalCalibrate.classList.contains("open")) {
          closeModal();
        }
      });
    }

    if (btnRunCalib) {
      btnRunCalib.addEventListener("click", () => {
        if (!this.landmarkEngine.isTracking && !this.isSimulationMode) {
          this.activateSimulationMode(true);
        }
        if (this.isSimulationMode) {
          this.activeSimGesture = "OPEN_PALM";
        }
        this.isManualCalibrating = true;
        this.manualCalibStart = performance.now();
        this.manualCalibSamples = [];
        if (this.modalStepLabel) this.modalStepLabel.textContent = "STEP 1 OF 2: SAMPLING LANDMARKS...";
        if (this.modalInstruction) {
          this.modalInstruction.textContent = "Hold steady for 1.5s while measuring palm geometry and noise floor...";
        }
      });
    }

    if (btnResetCalib) {
      btnResetCalib.addEventListener("click", () => {
        const defaults = this.staticEngine.resetCalibration();
        this._applyCalibrationProfile(defaults, false);
        if (this.modalProgressBar) this.modalProgressBar.style.width = "0%";
        if (this.modalProgressText) this.modalProgressText.textContent = "0%";
        if (this.modalStepLabel) this.modalStepLabel.textContent = "STEP 1 OF 2: OPEN PALM SAMPLING";
        if (this.modalInstruction) {
          this.modalInstruction.textContent =
            "Defaults restored. Hold an Open Palm steady or click \"Capture Baseline\".";
        }
        this._showToast("Calibration reset to default geometric thresholds.");
      });
    }
  }

  _openCalibrationModal() {
    if (!this.modalCalibrate) return;
    this._applyCalibrationProfile(this.staticEngine.getCalibrationProfile(), false);
    if (!this.staticEngine.getCalibrationProfile().isCalibrated) {
      if (this.modalProgressBar) this.modalProgressBar.style.width = "0%";
      if (this.modalProgressText) this.modalProgressText.textContent = "0%";
    }
    this.modalCalibrate.classList.add("open");
    const runBtn = document.getElementById("btn-run-calibration");
    if (runBtn) runBtn.focus();
  }
}

window.addEventListener("DOMContentLoaded", () => {
  const app = new AntigravityApp();
  app.init().catch(err => console.error("Error bootstrapping Antigravity App:", err));
});
