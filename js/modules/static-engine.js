/**
 * MODULE 2: STATIC RECOGNITION ENGINE
 * Rotation-invariant 3D geometric posture classifier using joint flexion angles
 * and calibrated user baseline proportions.
 * Includes full statistical calibration from multi-frame landmark samples.
 */

const CALIBRATION_STORAGE_KEY = "antigravity_cv_calibration_v1";

export class StaticRecognitionEngine {
  constructor() {
    this.confidenceThreshold = 0.70;
    this.defaultOffsets = {
      extensionRatio: 1.16,
      curlAngleDeg: 138,
      pinchThreshold: 0.24,
      palmScaleBaseline: 0.18,
      noiseFloor: 0.008,
      recommendedMinCutoff: 1.6,
      isCalibrated: false,
      calibratedAt: null,
      sampleCount: 0
    };
    this.userOffsets = this._loadStoredCalibration() || { ...this.defaultOffsets };
  }

  _loadStoredCalibration() {
    try {
      const raw = window.localStorage.getItem(CALIBRATION_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return { ...this.defaultOffsets, ...parsed };
    } catch {
      return null;
    }
  }

  _saveCalibration() {
    try {
      window.localStorage.setItem(CALIBRATION_STORAGE_KEY, JSON.stringify(this.userOffsets));
    } catch {
      // Ignore storage quota errors
    }
  }

  resetCalibration() {
    this.userOffsets = { ...this.defaultOffsets };
    try {
      window.localStorage.removeItem(CALIBRATION_STORAGE_KEY);
    } catch {
      // Ignore
    }
    return { ...this.userOffsets };
  }

  getCalibrationProfile() {
    return { ...this.userOffsets };
  }

  /**
   * Evaluates a single normalized 21-landmark frame and returns classified posture.
   * @param {Array<{x: number, y: number, z: number}>} landmarks - Normalized 3D coordinates.
   * @returns {{token: string, confidence: number, postureName: string, icon: string, category: string, features: object}}
   */
  classify(landmarks) {
    if (!landmarks || landmarks.length < 21) {
      return {
        token: "IDLE",
        confidence: 0,
        postureName: "No Hand Detected",
        icon: "✋",
        category: "control",
        features: {}
      };
    }

    const startTime = performance.now();
    const features = this._extractSpatialFeatures(landmarks);
    const candidate = this._evaluatePostures(features);
    candidate.features = features;
    candidate.evalTimeMs = performance.now() - startTime;

    return candidate;
  }

  /**
   * Computes 3D angle in degrees at vertex B for segments BA and BC.
   */
  _jointAngleDeg(a, b, c) {
    const v1x = a.x - b.x;
    const v1y = a.y - b.y;
    const v1z = a.z - b.z;
    const v2x = c.x - b.x;
    const v2y = c.y - b.y;
    const v2z = c.z - b.z;

    const m1 = Math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
    const m2 = Math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
    if (m1 < 1e-6 || m2 < 1e-6) return 180;

    const dot = (v1x * v2x + v1y * v2y + v1z * v2z) / (m1 * m2);
    const clamped = Math.max(-1, Math.min(1, dot));
    return (Math.acos(clamped) * 180) / Math.PI;
  }

  /**
   * Extracts rotation-invariant finger extensions, flexion angles, and inter-joint distances.
   */
  _extractSpatialFeatures(lm) {
    const dist = (i, j) => {
      const dx = lm[i].x - lm[j].x;
      const dy = lm[i].y - lm[j].y;
      const dz = lm[i].z - lm[j].z;
      return Math.sqrt(dx * dx + dy * dy + dz * dz);
    };

    const ratioMin = this.userOffsets.extensionRatio;
    const angleMin = this.userOffsets.curlAngleDeg;

    // Rotation-invariant finger extension check combining PIP flexion angle and wrist radial ratio
    const checkFinger = (mcp, pip, dip, tip) => {
      const tipDist = dist(tip, 0);
      const pipDist = dist(pip, 0);
      const radialRatio = pipDist > 1e-5 ? tipDist / pipDist : 1.0;
      const pipAngle = this._jointAngleDeg(lm[mcp], lm[pip], lm[dip]);
      const dipAngle = this._jointAngleDeg(lm[pip], lm[dip], lm[tip]);
      const meanAngle = (pipAngle + dipAngle) * 0.5;
      const extended = radialRatio > ratioMin && meanAngle > angleMin;
      return { extended, radialRatio, meanAngle };
    };

    // Thumb extension: CMC(1)-MCP(2)-IP(3)-TIP(4) angle + wrist/pinky-base spread
    const thumbAngle = this._jointAngleDeg(lm[2], lm[3], lm[4]);
    const thumbTipDist = dist(4, 0);
    const thumbIpDist = dist(3, 0);
    const thumbSpreadToPinkyMcp = dist(4, 17);
    const thumbToMiddleMcp = dist(4, 9);
    const palmWidth = Math.max(0.1, dist(5, 17));

    // A thumb is tucked into a fist when its tip stays near the palm/knuckles and is not pointing sharply up/down
    const isPointingVerticalUp = lm[4].y < lm[3].y && lm[3].y < lm[2].y && lm[4].y < lm[5].y - 0.05;
    const isPointingVerticalDown = lm[4].y > lm[3].y && lm[3].y > lm[2].y && lm[4].y > lm[0].y - 0.05;
    const isThumbTuckedInPalm =
      !isPointingVerticalUp &&
      !isPointingVerticalDown &&
      thumbToMiddleMcp < palmWidth * 0.88 &&
      thumbTipDist < dist(5, 0) * 1.15;

    const isThumbExtended =
      !isThumbTuckedInPalm &&
      ((thumbTipDist > thumbIpDist * 1.08 && thumbAngle > 130) ||
       (thumbSpreadToPinkyMcp > palmWidth * 1.35 && thumbAngle > 125));

    const index = checkFinger(5, 6, 7, 8);
    const middle = checkFinger(9, 10, 11, 12);
    const ring = checkFinger(13, 14, 15, 16);
    const pinky = checkFinger(17, 18, 19, 20);

    // Key Inter-fingertip distances
    const thumbIndexDist = dist(4, 8);
    const thumbMiddleDist = dist(4, 12);
    const indexMiddleDist = dist(8, 12);

    // Semantic vertical thumb orientation for Thumbs Up / Thumbs Down
    const isThumbUp = isThumbExtended && isPointingVerticalUp;
    const isThumbDown = isThumbExtended && isPointingVerticalDown;

    const extendedFingersCount =
      (index.extended ? 1 : 0) +
      (middle.extended ? 1 : 0) +
      (ring.extended ? 1 : 0) +
      (pinky.extended ? 1 : 0);

    return {
      isThumbExtended,
      isIndexExtended: index.extended,
      isMiddleExtended: middle.extended,
      isRingExtended: ring.extended,
      isPinkyExtended: pinky.extended,
      isThumbUp,
      isThumbDown,
      thumbIndexDist,
      thumbMiddleDist,
      indexMiddleDist,
      palmWidth,
      extensionRatios: [
        index.radialRatio,
        middle.radialRatio,
        ring.radialRatio,
        pinky.radialRatio
      ],
      fingerAngles: [
        thumbAngle,
        index.meanAngle,
        middle.meanAngle,
        ring.meanAngle,
        pinky.meanAngle
      ],
      extendedFingersCount,
      allExtended: isThumbExtended && extendedFingersCount === 4,
      allCurled: !isThumbExtended && extendedFingersCount === 0
    };
  }

  /**
   * Computes posture confidence dynamically from geometric feature margins.
   */
  _scoreConfidence(baseScore, margin = 0.04) {
    return Math.max(0.72, Math.min(0.99, baseScore + Math.min(0.06, margin)));
  }

  /**
   * Matches spatial features against posture dictionary.
   */
  _evaluatePostures(f) {
    const p = this.userOffsets;

    // 1. OK SIGN (Thumb touches index tip, middle & ring extended)
    if (f.thumbIndexDist < p.pinchThreshold && f.isMiddleExtended && f.isRingExtended) {
      const margin = (p.pinchThreshold - f.thumbIndexDist) * 0.4;
      return {
        token: "OK_SIGN",
        confidence: this._scoreConfidence(0.92, margin),
        postureName: "OK / Perfect",
        icon: "👌",
        category: "conversational"
      };
    }

    // 2. PINCH (Thumb tip touches index tip, other fingers mostly curled)
    if (f.thumbIndexDist < p.pinchThreshold && f.extendedFingersCount <= 1) {
      const margin = (p.pinchThreshold - f.thumbIndexDist) * 0.4;
      return {
        token: "PINCH",
        confidence: this._scoreConfidence(0.91, margin),
        postureName: "Pinch (Select)",
        icon: "🤏",
        category: "control"
      };
    }

    // 3. THUMBS UP (Affirmative confirmation)
    if (f.isThumbUp && f.extendedFingersCount === 0) {
      return {
        token: "THUMBS_UP",
        confidence: 0.96,
        postureName: "Thumbs Up (Confirm)",
        icon: "👍",
        category: "affirmative"
      };
    }

    // 4. THUMBS DOWN (Negative / Cancel)
    if (f.isThumbDown && f.extendedFingersCount === 0) {
      return {
        token: "THUMBS_DOWN",
        confidence: 0.95,
        postureName: "Thumbs Down (No)",
        icon: "👎",
        category: "urgent"
      };
    }

    // 5. OPEN PALM (Hold 1.5s to Calibrate)
    if (f.allExtended) {
      const avgRatio = f.extensionRatios.reduce((a, b) => a + b, 0) / 4;
      const margin = Math.max(0, (avgRatio - p.extensionRatio) * 0.15);
      return {
        token: "OPEN_PALM",
        confidence: this._scoreConfidence(0.94, margin),
        postureName: "Open Palm (Calibrate)",
        icon: "✋",
        category: "control"
      };
    }

    // 6. CLOSED FIST (Emergency Stop / Rest)
    if (f.allCurled) {
      return {
        token: "FIST",
        confidence: 0.95,
        postureName: "Closed Fist (Stop)",
        icon: "✊",
        category: "urgent"
      };
    }

    // 7. POINTING INDEX (Look / Select) or ASL 'L' (strictly perpendicular abducted thumb)
    if (f.isIndexExtended && !f.isMiddleExtended && !f.isRingExtended && !f.isPinkyExtended) {
      if (f.isThumbExtended && f.fingerAngles[0] > 145 && f.thumbIndexDist > f.palmWidth * 1.65) {
        return {
          token: "ASL_L",
          confidence: 0.92,
          postureName: "Letter 'L'",
          icon: "👆",
          category: "alphabet"
        };
      }
      return {
        token: "POINTING",
        confidence: 0.94,
        postureName: "Pointing Index",
        icon: "☝️",
        category: "conversational"
      };
    }

    // 8. PEACE / VICTORY / TWO
    if (f.isIndexExtended && f.isMiddleExtended && !f.isRingExtended && !f.isPinkyExtended) {
      return {
        token: "PEACE_V",
        confidence: 0.95,
        postureName: "Peace / Two",
        icon: "✌️",
        category: "conversational"
      };
    }

    // 9. THREE / ASL 'W'
    if (f.isIndexExtended && f.isMiddleExtended && f.isRingExtended && !f.isPinkyExtended) {
      return {
        token: "THREE",
        confidence: 0.92,
        postureName: "Three / 'W'",
        icon: "🤟",
        category: "alphabet"
      };
    }

    // 10. ROCK ON (Index + Pinky extended)
    if (f.isIndexExtended && !f.isMiddleExtended && !f.isRingExtended && f.isPinkyExtended) {
      return {
        token: "ROCK_ON",
        confidence: 0.94,
        postureName: "Rock On / Great",
        icon: "🤘",
        category: "conversational"
      };
    }

    // 11. CALL ME / ASL 'Y' (Thumb + Pinky extended)
    if (f.isThumbExtended && !f.isIndexExtended && !f.isMiddleExtended && !f.isRingExtended && f.isPinkyExtended) {
      return {
        token: "CALL_ME",
        confidence: 0.94,
        postureName: "Letter 'Y' / Call",
        icon: "🤙",
        category: "conversational"
      };
    }

    // 12. FOUR FINGERS
    if (!f.isThumbExtended && f.extendedFingersCount === 4) {
      return {
        token: "FOUR",
        confidence: 0.91,
        postureName: "Four",
        icon: "🖐️",
        category: "alphabet"
      };
    }

    return {
      token: "UNKNOWN",
      confidence: 0.45,
      postureName: "Transitional Gesture",
      icon: "👋",
      category: "conversational"
    };
  }

  /**
   * Computes personalized calibration parameters from collected Open Palm samples.
   * @param {Array<{landmarks: Array, palmScale: number}>} samples
   * @returns {object} Updated calibration profile
   */
  calibrateFromSamples(samples) {
    if (!samples || samples.length < 5) {
      return this.getCalibrationProfile();
    }

    const extensionSamples = [];
    const angleSamples = [];
    const palmWidthSamples = [];
    const palmScaleSamples = [];
    const indexTipPositions = [];

    for (const s of samples) {
      if (!s.landmarks || s.landmarks.length < 21) continue;
      const f = this._extractSpatialFeatures(s.landmarks);
      extensionSamples.push(...f.extensionRatios);
      angleSamples.push(...f.fingerAngles.slice(1)); // 4 fingers
      palmWidthSamples.push(f.palmWidth);
      if (s.palmScale > 0) palmScaleSamples.push(s.palmScale);
      indexTipPositions.push(s.landmarks[8]);
    }

    const mean = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;

    // 1. Extension ratio baseline (set threshold to 78% of user's open-palm extension)
    const meanExtRatio = mean(extensionSamples) || 1.48;
    const calibratedExtensionRatio = Math.max(1.08, Math.min(1.28, meanExtRatio * 0.78));

    // 2. Flexion angle baseline (set threshold to 80% of open-palm straightness)
    const meanAngle = mean(angleSamples) || 172;
    const calibratedCurlAngle = Math.max(125, Math.min(148, meanAngle * 0.82));

    // 3. Proportional pinch aperture from user's palm width
    const meanPalmWidth = mean(palmWidthSamples) || 0.36;
    const calibratedPinch = Math.max(0.18, Math.min(0.32, meanPalmWidth * 0.65));

    // 4. Palm scale baseline for depth / push detection
    const meanPalmScale = mean(palmScaleSamples) || this.defaultOffsets.palmScaleBaseline;

    // 5. Sensor noise floor (RMS std dev of index fingertip while held steady)
    let noiseFloor = 0.006;
    if (indexTipPositions.length > 4) {
      const mx = mean(indexTipPositions.map(p => p.x));
      const my = mean(indexTipPositions.map(p => p.y));
      const mz = mean(indexTipPositions.map(p => p.z));
      const variance = mean(indexTipPositions.map(p =>
        (p.x - mx) ** 2 + (p.y - my) ** 2 + (p.z - mz) ** 2
      ));
      noiseFloor = Math.max(0.001, Math.min(0.05, Math.sqrt(variance)));
    }

    // Higher sensor jitter -> lower minCutoff for stronger smoothing
    const recommendedMinCutoff = Math.max(0.9, Math.min(2.4, 2.2 - noiseFloor * 32));

    this.userOffsets = {
      extensionRatio: Number(calibratedExtensionRatio.toFixed(3)),
      curlAngleDeg: Number(calibratedCurlAngle.toFixed(1)),
      pinchThreshold: Number(calibratedPinch.toFixed(3)),
      palmScaleBaseline: Number(meanPalmScale.toFixed(3)),
      noiseFloor: Number(noiseFloor.toFixed(4)),
      recommendedMinCutoff: Number(recommendedMinCutoff.toFixed(2)),
      isCalibrated: true,
      calibratedAt: new Date().toISOString(),
      sampleCount: samples.length
    };

    this._saveCalibration();
    console.log("✓ Static Engine Calibrated:", this.userOffsets);
    return this.getCalibrationProfile();
  }
}
