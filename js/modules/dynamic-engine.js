/**
 * MODULE 3: DYNAMIC SEQUENCE ENGINE
 * Sliding temporal window processor evaluating motion vectors, velocity,
 * oscillation excursion, and palm-scale depth delta.
 */

export class DynamicSequenceEngine {
  constructor(windowSize = 28) {
    this.windowSize = windowSize;
    this.buffer = []; // Ring buffer storing { timestamp, landmarks, wrist, palmScale, motionEnergy }
    this.minMotionThreshold = 0.075; // Calibrated normalized motion energy floor
    this.cooldownFrames = 0;
  }

  /**
   * Adapts dynamic motion threshold from measured calibration noise floor.
   */
  setNoiseFloor(noiseFloor) {
    this.minMotionThreshold = Math.max(0.05, Math.min(0.18, 0.065 + noiseFloor * 1.5));
  }

  /**
   * Pushes a new frame into the temporal window and evaluates dynamic motion.
   * @param {object} frameData - { hasHand, rawLandmarks, normalizedLandmarks, palmScale, motionEnergy }
   * @returns {{token: string, confidence: number, gestureName: string, icon: string, category: string, trajectory: string} | null}
   */
  processFrame(frameData) {
    if (!frameData.hasHand || !frameData.normalizedLandmarks || !frameData.rawLandmarks) {
      if (this.buffer.length > 0) this.buffer.shift();
      return null;
    }

    const wrist = frameData.rawLandmarks[0];
    const frameEntry = {
      timestamp: performance.now(),
      landmarks: frameData.normalizedLandmarks,
      wrist: { x: wrist.x, y: wrist.y, z: wrist.z || 0 },
      palmScale: frameData.palmScale || 0.18,
      motionEnergy: frameData.motionEnergy || 0
    };

    this.buffer.push(frameEntry);
    if (this.buffer.length > this.windowSize) {
      this.buffer.shift();
    }

    if (this.cooldownFrames > 0) {
      this.cooldownFrames--;
      return null;
    }

    // Require at least 14 frames to evaluate trajectory cleanly
    if (this.buffer.length < 14) {
      return null;
    }

    const avgEnergy = this.buffer.reduce((acc, f) => acc + f.motionEnergy, 0) / this.buffer.length;
    if (avgEnergy < this.minMotionThreshold) {
      return null; // Hand is stationary; static engine handles posture
    }

    return this._evaluateTrajectory(avgEnergy);
  }

  /**
   * Analyzes trajectory displacement, oscillation excursion, and palm-scale growth.
   */
  _evaluateTrajectory(avgEnergy) {
    const first = this.buffer[0].wrist;
    const last = this.buffer[this.buffer.length - 1].wrist;

    const deltaX = last.x - first.x;
    const deltaY = last.y - first.y;
    const totalDx = Math.abs(deltaX);
    const totalDy = Math.abs(deltaY);

    // 1. HORIZONTAL SWIPES (Mirrored webcam: moving physical hand right decreases raw X)
    if (totalDx > 0.24 && totalDx > totalDy * 1.75) {
      if (deltaX < -0.24) {
        this.cooldownFrames = 24;
        return {
          token: "SWIPE_RIGHT",
          confidence: Math.min(0.96, 0.78 + totalDx * 0.5),
          gestureName: "Swipe Right (Speak)",
          icon: "👉",
          category: "control",
          trajectory: "horizontal-right"
        };
      } else if (deltaX > 0.24) {
        this.cooldownFrames = 24;
        return {
          token: "SWIPE_LEFT",
          confidence: Math.min(0.96, 0.78 + totalDx * 0.5),
          gestureName: "Swipe Left (Clear)",
          icon: "👈",
          category: "control",
          trajectory: "horizontal-left"
        };
      }
    }

    // 2. VERTICAL SWIPES
    if (totalDy > 0.24 && totalDy > totalDx * 1.75) {
      if (deltaY < -0.24) {
        this.cooldownFrames = 24;
        return {
          token: "SWIPE_UP",
          confidence: 0.92,
          gestureName: "Swipe Up (Volume +)",
          icon: "👆",
          category: "control",
          trajectory: "vertical-up"
        };
      } else if (deltaY > 0.24) {
        this.cooldownFrames = 24;
        return {
          token: "SWIPE_DOWN",
          confidence: 0.92,
          gestureName: "Swipe Down (Volume -)",
          icon: "👇",
          category: "control",
          trajectory: "vertical-down"
        };
      }
    }

    // 3. OSCILLATION / WAVE (Hello / Goodbye sign)
    // Require both >= 3 reversals above velocity deadzone AND meaningful horizontal excursion
    let minX = 1;
    let maxX = 0;
    let directionChangesX = 0;
    let lastDir = 0;

    for (let i = 1; i < this.buffer.length; i++) {
      const xCurr = this.buffer[i].wrist.x;
      if (xCurr < minX) minX = xCurr;
      if (xCurr > maxX) maxX = xCurr;

      const vx = xCurr - this.buffer[i - 1].wrist.x;
      if (Math.abs(vx) > 0.008) {
        const dir = vx > 0 ? 1 : -1;
        if (lastDir !== 0 && dir !== lastDir) {
          directionChangesX++;
        }
        lastDir = dir;
      }
    }

    const waveAmplitude = maxX - minX;
    if (directionChangesX >= 3 && waveAmplitude > 0.075 && avgEnergy > this.minMotionThreshold * 1.15) {
      this.cooldownFrames = 28;
      return {
        token: "WAVE_HELLO",
        confidence: Math.min(0.96, 0.84 + waveAmplitude),
        gestureName: "Hand Wave (Hello / Bye)",
        icon: "👋",
        category: "conversational",
        trajectory: "oscillating-wave"
      };
    }

    // 4. PUSH FORWARD / DEPTH TRIGGER (Measured via palm scale growth toward camera)
    const firstScale = this.buffer[0].palmScale;
    const lastScale = this.buffer[this.buffer.length - 1].palmScale;
    if (firstScale > 0.05 && lastScale / firstScale > 1.28 && totalDx < 0.14 && totalDy < 0.14) {
      this.cooldownFrames = 26;
      return {
        token: "PUSH_FORWARD",
        confidence: 0.90,
        gestureName: "Push Forward (Confirm)",
        icon: "🫸",
        category: "control",
        trajectory: "forward-depth"
      };
    }

    return null;
  }

  /**
   * Clears temporal buffer.
   */
  reset() {
    this.buffer = [];
    this.cooldownFrames = 0;
  }
}
