/**
 * MODULE 4: INTEGRATION & LOGIC CONTROLLER
 * Bayesian Arbiter fusing static & dynamic gesture probabilities with:
 * - Edge-triggered / release-gated static commitment (prevents infinite token spam!)
 * - Time-accurate 1500ms Open-Palm hold latch with real calibration sample collection
 * - Context-aware grammar synthesizer turning raw sign tokens into natural human speech
 */

export class ArbiterLogicController {
  constructor(options = {}) {
    this.staticWeight = options.staticWeight || 0.55;
    this.dynamicWeight = options.dynamicWeight || 0.45;
    this.debounceRequiredFrames = options.debounceFrames || 5;
    this.cooldownFrames = options.cooldownFrames || 18;

    // Temporal smoothing & edge-trigger state
    this.candidateHistory = [];
    this.lastCommittedToken = null;
    this.activeHeldStaticToken = null; // Prevents same static gesture spamming while continuously held
    this.remainingCooldown = 0;

    // Time-based zero-click calibration hold state (1500ms regardless of 30/60/120Hz FPS)
    this.holdDurationMs = options.holdDurationMs || 1500;
    this.openPalmHoldStart = null;
    this.calibrationLatched = false; // Must release Open Palm before calibrating again
    this.calibrationSamples = [];

    // Sentence composition buffer
    this.tokenStream = [];
    this.maxTokenStreamLength = 8;
    this.lastSentence = "";
    this.currentSentiment = "conversational";

    // Callbacks
    this.onGestureRegistered = null;
    this.onSentenceReady = null;
    this.onTouchlessAction = null;
    this.onHoldProgress = null;
    this.onCalibrationSamplesReady = null;
  }

  /**
   * Main fusion step called every frame.
   * Fuses static and dynamic probabilities using kinematic motion energy bias.
   */
  evaluate(staticResult, dynamicResult, motionEnergy = 0, frameMeta = {}) {
    if (this.remainingCooldown > 0) {
      this.remainingCooldown--;
    }

    // 1. Evaluate time-based Hold-to-Calibrate gesture & gather calibration samples
    this._evaluateHoldGestures(staticResult, frameMeta);

    // 2. Release static hold gate when posture changes or returns to idle/unknown
    if (!staticResult || staticResult.token === "IDLE" || staticResult.token === "UNKNOWN") {
      this.activeHeldStaticToken = null;
    } else if (this.activeHeldStaticToken && staticResult.token !== this.activeHeldStaticToken) {
      this.activeHeldStaticToken = null;
    }

    // 3. Motion-biased Bayesian Arbiter
    let activeCandidate = null;

    if (dynamicResult && dynamicResult.confidence > 0.78) {
      const fusedScore =
        dynamicResult.confidence * this.dynamicWeight +
        Math.min(1, motionEnergy * 2.5) * this.staticWeight;

      if (fusedScore > 0.45) {
        activeCandidate = {
          token: dynamicResult.token,
          confidence: dynamicResult.confidence,
          name: dynamicResult.gestureName,
          icon: dynamicResult.icon,
          mode: "dynamic",
          category: dynamicResult.category
        };
      }
    } else if (
      staticResult &&
      staticResult.confidence > 0.70 &&
      staticResult.token !== "UNKNOWN" &&
      staticResult.token !== "IDLE" &&
      motionEnergy < 0.22 // Suppress static misclassification during fast transitions
    ) {
      activeCandidate = {
        token: staticResult.token,
        confidence: staticResult.confidence,
        name: staticResult.postureName,
        icon: staticResult.icon,
        mode: "static",
        category: staticResult.category
      };
    }

    if (!activeCandidate) {
      this.candidateHistory = [];
      return null;
    }

    // 4. OPEN_PALM is a calibration/ready control posture — do not append it as a spoken token loop
    if (activeCandidate.token === "OPEN_PALM") {
      this.candidateHistory = [];
      return null;
    }

    // 5. Edge-trigger guard: if this static posture already committed during this continuous hold, wait for release
    if (activeCandidate.mode === "static" && this.activeHeldStaticToken === activeCandidate.token) {
      return null;
    }

    // 6. Temporal Debounce Filter
    this.candidateHistory.push(activeCandidate.token);
    if (this.candidateHistory.length > this.debounceRequiredFrames) {
      this.candidateHistory.shift();
    }

    const isStable =
      this.candidateHistory.length === this.debounceRequiredFrames &&
      this.candidateHistory.every(t => t === activeCandidate.token);

    if (isStable && (this.remainingCooldown === 0 || this.lastCommittedToken !== activeCandidate.token)) {
      if (activeCandidate.mode === "static") {
        this.activeHeldStaticToken = activeCandidate.token;
      }
      return this._commitGesture(activeCandidate);
    }

    return null;
  }

  /**
   * Tracks sustained Open Palm hold using real elapsed milliseconds and collects
   * steady landmark frames for real geometric calibration.
   */
  _evaluateHoldGestures(staticResult, frameMeta) {
    const now = performance.now();

    if (!staticResult || staticResult.token !== "OPEN_PALM") {
      // Released Open Palm: unlatch calibration and decay progress smoothly
      this.openPalmHoldStart = null;
      this.calibrationLatched = false;
      this.calibrationSamples = [];
      if (this.onHoldProgress) this.onHoldProgress("OPEN_PALM", 0);
      return;
    }

    // Still holding Open Palm after calibration just completed: stay latched at 100% until released
    if (this.calibrationLatched) {
      if (this.onHoldProgress) this.onHoldProgress("OPEN_PALM", 1.0);
      return;
    }

    if (this.openPalmHoldStart === null) {
      this.openPalmHoldStart = now;
      this.calibrationSamples = [];
    }

    if (frameMeta && frameMeta.normalizedLandmarks) {
      this.calibrationSamples.push({
        landmarks: frameMeta.normalizedLandmarks,
        palmScale: frameMeta.palmScale || 0.18
      });
    }

    const elapsed = now - this.openPalmHoldStart;
    const progress = Math.min(1.0, elapsed / this.holdDurationMs);
    if (this.onHoldProgress) this.onHoldProgress("OPEN_PALM", progress);

    if (elapsed >= this.holdDurationMs) {
      this.calibrationLatched = true;
      const samplesCopy = [...this.calibrationSamples];
      this.calibrationSamples = [];

      if (this.onCalibrationSamplesReady) {
        this.onCalibrationSamplesReady(samplesCopy);
      }
      if (this.onTouchlessAction) {
        this.onTouchlessAction("CALIBRATE_BASELINE", samplesCopy);
      }
    }
  }

  /**
   * Resets hand presence state when tracking loses the hand.
   */
  resetIdle() {
    this.candidateHistory = [];
    this.activeHeldStaticToken = null;
    this.openPalmHoldStart = null;
    this.calibrationLatched = false;
    this.calibrationSamples = [];
    if (this.onHoldProgress) this.onHoldProgress("OPEN_PALM", 0);
  }

  /**
   * Commits an authenticated gesture into the stream, triggering acoustic confirmation and NLP.
   */
  _commitGesture(gesture) {
    this.lastCommittedToken = gesture.token;
    this.remainingCooldown = this.cooldownFrames;
    this.candidateHistory = [];

    if (this.onGestureRegistered) {
      this.onGestureRegistered(gesture);
    }

    // Handle touchless control commands
    if (gesture.token === "SWIPE_LEFT") {
      this.clearTokenBuffer();
      if (this.onTouchlessAction) this.onTouchlessAction("CLEAR_BUFFER");
      return gesture;
    }

    if (gesture.token === "SWIPE_RIGHT") {
      this.flushSentence();
      if (this.onTouchlessAction) this.onTouchlessAction("SPEAK_NOW");
      return gesture;
    }

    if (gesture.token === "OPEN_PALM") {
      // Manual test click on Open Palm in the dictionary triggers calibration info cleanly
      if (this.onTouchlessAction) this.onTouchlessAction("CALIBRATE_BASELINE", []);
      return gesture;
    }

    // Append to capped token stream for NLP translation
    this.tokenStream.push(gesture.token);
    if (this.tokenStream.length > this.maxTokenStreamLength) {
      this.tokenStream.shift();
    }

    const naturalSentence = this.synthesizeSentence(this.tokenStream);
    this.lastSentence = naturalSentence;

    if (this.onSentenceReady) {
      this.onSentenceReady({
        rawTokens: [...this.tokenStream],
        sentence: naturalSentence,
        sentiment: this.currentSentiment,
        lastGesture: gesture
      });
    }

    return gesture;
  }

  /**
   * Grammar Engine: Converts gesture tokens into fluent, expressive sentences.
   */
  synthesizeSentence(tokens) {
    if (tokens.length === 0) return "";

    const lastToken = tokens[tokens.length - 1];

    const PHRASE_MAP = {
      WAVE_HELLO: "Hello! It is wonderful to meet you.",
      THUMBS_UP: "Yes, I completely agree.",
      THUMBS_DOWN: "No, that is not correct.",
      OK_SIGN: "Everything is working smoothly, thank you.",
      PEACE_V: "Wishing you peace and positivity.",
      POINTING: "Please look over there.",
      ROCK_ON: "Awesome! You are doing fantastic.",
      CALL_ME: "Please give me a call later.",
      FIST: "Emergency alert: Please stop immediately!",
      PINCH: "Option selected successfully.",
      ASL_L: "Living life to the fullest.",
      THREE: "Counting three steps ahead.",
      FOUR: "All four channels are operational.",
      SWIPE_UP: "Increasing audio volume.",
      SWIPE_DOWN: "Decreasing audio volume.",
      PUSH_FORWARD: "Confirmed selection."
    };

    if (PHRASE_MAP[lastToken]) {
      const sentence = PHRASE_MAP[lastToken];
      this._updateSentiment(sentence);
      return sentence;
    }

    let sentence;
    if (tokens.includes("FIST")) {
      sentence = "Attention: Critical alert detected!";
    } else {
      sentence = `Received input: ${tokens.join(", ")}.`;
    }

    this._updateSentiment(sentence);
    return sentence;
  }

  _updateSentiment(text) {
    const lower = text.toLowerCase();
    if (/urgent|stop|emergency|critical|alert|danger|help|not correct/.test(lower)) {
      this.currentSentiment = "urgent";
    } else if (/\?|what|how|where|when|why/.test(lower)) {
      this.currentSentiment = "question";
    } else if (/yes|agree|correct|perfect|smoothly|positive|awesome|confirmed|selected/.test(lower)) {
      this.currentSentiment = "affirmative";
    } else {
      this.currentSentiment = "conversational";
    }
  }

  clearTokenBuffer() {
    this.tokenStream = [];
    this.lastSentence = "";
    this.currentSentiment = "conversational";
    if (this.onSentenceReady) {
      this.onSentenceReady({
        rawTokens: [],
        sentence: "Buffer cleared. Ready for next gesture.",
        sentiment: "conversational",
        lastGesture: null,
        silent: true
      });
    }
  }

  flushSentence() {
    if (this.tokenStream.length === 0) return null;
    const finalSentence = this.synthesizeSentence(this.tokenStream);
    this.tokenStream = [];
    return finalSentence;
  }
}
