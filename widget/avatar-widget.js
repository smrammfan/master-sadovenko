import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

function joinUrl(base, path) {
  if (!path) return base;
  if (/^https?:\/\//i.test(path)) return path;
  return base.replace(/\/+$/, "") + "/" + path.replace(/^\/+/, "");
}

function parseServerTiming(headerValue) {
  const out = {};
  const s = (headerValue || "").trim();
  if (!s) return out;
  for (const part of s.split(",")) {
    const p = part.trim();
    if (!p) continue;
    const [name, ...attrs] = p.split(";").map((x) => x.trim());
    if (!name) continue;
    for (const a of attrs) {
      const m = /^dur=([0-9.]+)$/i.exec(a);
      if (m) {
        const ms = Number(m[1]);
        if (Number.isFinite(ms)) out[name] = ms;
      }
    }
  }
  return out;
}

function formatMetricsMs(msObj) {
  if (!msObj || typeof msObj !== "object") return "";
  const pick = (k) => {
    const v = msObj[k];
    return Number.isFinite(v) ? v : null;
  };

  const conv = pick("convert_ms") ?? pick("convert");
  const stt = pick("stt_ms") ?? pick("stt");
  const rag = pick("rag_ms") ?? pick("rag");
  const llm = pick("llm_ms") ?? pick("llm");
  const tts = pick("tts_ms") ?? pick("tts");
  const total = pick("total_ms") ?? pick("total");

  const fmt = (ms) => {
    if (ms == null) return null;
    const s = ms / 1000;
    if (s < 1) return `${Math.round(ms)}ms`;
    if (s < 10) return `${s.toFixed(2)}s`;
    return `${s.toFixed(1)}s`;
  };

  const parts = [];
  const fConv = fmt(conv);
  const fStt = fmt(stt);
  const fRag = fmt(rag);
  const fLlm = fmt(llm);
  const fTts = fmt(tts);
  const fTotal = fmt(total);

  if (fConv) parts.push(`convert ${fConv}`);
  if (fStt) parts.push(`stt ${fStt}`);
  if (fRag) parts.push(`rag ${fRag}`);
  if (fLlm) parts.push(`llm ${fLlm}`);
  if (fTts) parts.push(`tts ${fTts}`);
  if (fTotal) parts.push(`total ${fTotal}`);

  return parts.length ? parts.join(", ") : "";
}

const UI_TEXT = {
  en: {
    idle: "Idle",
    ready: "Ready",
    record: "Record",
    stop: "Stop",
    send: "Send",
    transcript: "Transcript",
    answer: "Answer",
    avatar: "Avatar",
    language: "Language",
    placeholder: "Type a question (optional)…",
    loadingAvatar: "Loading avatar…",
    webglFallback: "WebGL unavailable; using 2D avatar",
    microphoneRequest: "Requesting microphone…",
    recording: "Recording…",
    processing: "Processing…",
    transcribingThinking: "Transcribing + thinking…",
    thinking: "Thinking…",
    speaking: "Speaking…",
    audioBlocked: "Audio is blocked by the browser. Click the page once and try again.",
    healthError: "Backend not reachable: ",
    microphoneError: "Microphone error: ",
    voiceError: "Voice request error: ",
    chatError: "Chat error: ",
    avatarLoadError: "Avatar load failed (using default): ",
    defaultAvatar: "Default",
  },
  uk: {
    idle: "Очікування",
    ready: "Готово",
    record: "Запис",
    stop: "Стоп",
    send: "Надіслати",
    transcript: "Транскрипт",
    answer: "Відповідь",
    avatar: "Аватар",
    language: "Мова",
    placeholder: "Введіть запитання (необов'язково)…",
    loadingAvatar: "Завантаження аватара…",
    webglFallback: "WebGL недоступний; використовується 2D-аватар",
    microphoneRequest: "Запит доступу до мікрофона…",
    recording: "Йде запис…",
    processing: "Обробка…",
    transcribingThinking: "Розпізнавання + генерація відповіді…",
    thinking: "Генерація відповіді…",
    speaking: "Озвучення…",
    audioBlocked: "Браузер блокує аудіо. Клацніть сторінку один раз і повторіть спробу.",
    healthError: "Бекенд недоступний: ",
    microphoneError: "Помилка мікрофона: ",
    voiceError: "Помилка voice-запиту: ",
    chatError: "Помилка чату: ",
    avatarLoadError: "Не вдалося завантажити аватар (використовується типовий): ",
    defaultAvatar: "Типовий",
  },
};

class CampusAvatar extends HTMLElement {
  static get observedAttributes() {
    return ["api-base", "avatar-url", "avatars", "language"];
  }

  constructor() {
    super();
    this.attachShadow({ mode: "open" });

    this.state = {
      blink: 0,
      gazeX: 0,
      gazeY: 0,
      mouth: 0,
      status: "Idle",
      transcript: "",
      answer: "",
    };

    this._raf = null;
    this._lastT = performance.now();
    this._recorder = null;
    this._recChunks = [];
    this._micStream = null;

    this._audioCtx = null;
    this._analyser = null;
    this._timeData = null;
    this._currentSource = null;

    // three.js
    this._renderer = null;
    this._scene = null;
    this._camera = null;
    this._vrm = null;
    this._vrmLoading = null;
    this._vrmLoadSeq = 0;
    this._use3d = false;
    this._defaultAvatar = null;
    this._avatarRow = null;
    this._avatarSelect = null;
    this._languageRow = null;
    this._languageSelect = null;
    this._transcriptLabel = null;
    this._answerLabel = null;

    const style = document.createElement("style");
    style.textContent = `
      :host { display:block; width:320px; height:440px; }
      .root {
        height: 100%;
        border: 1px solid rgba(0,0,0,0.12);
        border-radius: 16px;
        overflow: hidden;
        background: #fff;
        font-family: ui-sans-serif, system-ui, -apple-system;
        display: grid;
        grid-template-rows: 300px auto;
      }
      .stage {
        position: relative;
        width: 100%;
        height: 300px;
        background: linear-gradient(180deg, #f7fbff, #ffffff);
      }
      canvas {
        width:100%;
        height:100%;
        display:block;
      }
      .canvas2d {
        position:absolute;
        inset:0;
      }
      .panel { padding: 12px; display: grid; gap: 10px; }
      .row { display:flex; gap: 8px; align-items: center; }
      button {
        appearance: none;
        border: 1px solid rgba(0,0,0,0.14);
        background: #f7f7f7;
        border-radius: 10px;
        padding: 8px 10px;
        cursor: pointer;
        font-weight: 600;
      }
      button:disabled { opacity: 0.6; cursor: not-allowed; }
      input {
        flex: 1;
        border: 1px solid rgba(0,0,0,0.14);
        border-radius: 10px;
        padding: 8px 10px;
        outline: none;
      }
      .status { font-size: 12px; color: #555; }
      .bubble {
        border: 1px solid rgba(0,0,0,0.10);
        border-radius: 12px;
        padding: 8px 10px;
        background: #fafafa;
        font-size: 13px;
        line-height: 1.35;
        max-height: 86px;
        overflow: auto;
        white-space: pre-wrap;
      }
      .label { font-size: 11px; color: #666; text-transform: uppercase; letter-spacing: 0.06em; }
      .danger { color: #a11; }
    `;

    const root = document.createElement("div");
    root.className = "root";

    const stage = document.createElement("div");
    stage.className = "stage";

    this.canvas3d = document.createElement("canvas");
    this.canvas3d.width = 640;
    this.canvas3d.height = 600;

    this.canvas2d = document.createElement("canvas");
    this.canvas2d.className = "canvas2d";
    this.canvas2d.width = 640;
    this.canvas2d.height = 600;
    this.ctx2d = this.canvas2d.getContext("2d");

    stage.append(this.canvas3d, this.canvas2d);

    const panel = document.createElement("div");
    panel.className = "panel";

    const controls = document.createElement("div");
    controls.className = "row";

    const languageRow = document.createElement("div");
    languageRow.className = "row";
    this._languageRow = languageRow;

    const languageLabel = document.createElement("div");
    languageLabel.className = "label";
    languageLabel.style.width = "70px";

    const languageSelect = document.createElement("select");
    languageSelect.style.flex = "1";
    languageSelect.style.border = "1px solid rgba(0,0,0,0.14)";
    languageSelect.style.borderRadius = "10px";
    languageSelect.style.padding = "8px 10px";
    languageSelect.style.background = "#fff";
    languageSelect.style.fontFamily = "inherit";
    languageSelect.style.fontSize = "13px";
    this._languageSelect = languageSelect;

    const languageOptions = [
      { value: "en", label: "English" },
      { value: "uk", label: "Українська" },
    ];
    for (const option of languageOptions) {
      const opt = document.createElement("option");
      opt.value = option.value;
      opt.textContent = option.label;
      languageSelect.append(opt);
    }
    languageRow.append(languageLabel, languageSelect);

    this.btnRec = document.createElement("button");

    this.btnStop = document.createElement("button");
    this.btnStop.disabled = true;

    controls.append(this.btnRec, this.btnStop);

    const textRow = document.createElement("div");
    textRow.className = "row";
    this.textInput = document.createElement("input");
    this.btnSend = document.createElement("button");
    textRow.append(this.textInput, this.btnSend);

    const status = document.createElement("div");
    status.className = "status";
    this.statusEl = status;

    const tLabel = document.createElement("div");
    tLabel.className = "label";
    this._transcriptLabel = tLabel;
    this.transcriptEl = document.createElement("div");
    this.transcriptEl.className = "bubble";

    const aLabel = document.createElement("div");
    aLabel.className = "label";
    this._answerLabel = aLabel;
    this.answerEl = document.createElement("div");
    this.answerEl.className = "bubble";

    // Optional avatar picker (enable with: avatars="Label|/path.vrm,Label2|/path2.vrm")
    const avatarRow = document.createElement("div");
    avatarRow.className = "row";
    avatarRow.style.display = "none";
    this._avatarRow = avatarRow;

    const avatarLabel = document.createElement("div");
    avatarLabel.className = "label";
    avatarLabel.style.width = "56px";

    const sel = document.createElement("select");
    sel.style.flex = "1";
    sel.style.border = "1px solid rgba(0,0,0,0.14)";
    sel.style.borderRadius = "10px";
    sel.style.padding = "8px 10px";
    sel.style.background = "#fff";
    sel.style.fontFamily = "inherit";
    sel.style.fontSize = "13px";
    this._avatarSelect = sel;

    avatarRow.append(avatarLabel, sel);

    this._languageLabel = languageLabel;
    this._avatarLabel = avatarLabel;

    panel.append(languageRow, avatarRow, controls, textRow, status, tLabel, this.transcriptEl, aLabel, this.answerEl);
    root.append(stage, panel);
    this.shadowRoot.append(style, root);
  }

  connectedCallback() {
    this.apiBase = this.getAttribute("api-base") || "http://localhost:8000";
    this.avatarUrl = (this.getAttribute("avatar-url") || "").trim();
    this.avatars = (this.getAttribute("avatars") || "").trim();
    this.language = ((this.getAttribute("language") || "en").trim().toLowerCase() === "uk") ? "uk" : "en";

    this.btnRec.onclick = () => this.startRecording();
    this.btnStop.onclick = () => this.stopRecording();

    this.btnSend.onclick = () => this.sendText();
    this.textInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this.sendText();
    });

    this._languageSelect.onchange = () => {
      this.setAttribute("language", this._languageSelect.value || "en");
    };

    this._applyLanguageUi();
    this._setStatus(this._ui().idle);
    this._checkHealth();
    this._setupAvatarPicker();
    this._init3d();
    this._loop();
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue === newValue) return;
    if (name === "api-base") this.apiBase = newValue || "http://localhost:8000";
    if (name === "avatar-url") {
      this.avatarUrl = (newValue || "").trim();
      if (this.isConnected) this._loadVrmIfConfigured();
    }
    if (name === "avatars") {
      this.avatars = (newValue || "").trim();
      if (this.isConnected) this._setupAvatarPicker();
    }
    if (name === "language") {
      const normalized = (newValue || "en").trim().toLowerCase();
      this.language = normalized === "uk" ? "uk" : "en";
      if (this.isConnected) this._applyLanguageUi();
    }
  }

  disconnectedCallback() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;

    if (this._micStream) {
      this._micStream.getTracks().forEach((t) => t.stop());
      this._micStream = null;
    }

    if (this._audioCtx) {
      this._audioCtx.close().catch(() => {});
      this._audioCtx = null;
    }
    this._currentSource = null;

    this._disposeVrm();
    if (this._renderer) {
      this._renderer.dispose();
      this._renderer = null;
    }
    this._scene = null;
    this._camera = null;
  }

  _setStatus(s, isError = false) {
    this.state.status = s;
    this.statusEl.textContent = s;
    this.statusEl.classList.toggle("danger", !!isError);
  }

  _ui() {
    return UI_TEXT[this.language] || UI_TEXT.en;
  }

  _statusWithMetrics(base, metricsText) {
    return metricsText ? `${base} (${metricsText})` : base;
  }

  _applyLanguageUi() {
    const ui = this._ui();
    if (this._languageSelect) this._languageSelect.value = this.language === "uk" ? "uk" : "en";
    if (this._languageLabel) this._languageLabel.textContent = ui.language;
    if (this._avatarLabel) this._avatarLabel.textContent = ui.avatar;
    if (this._transcriptLabel) this._transcriptLabel.textContent = ui.transcript;
    if (this._answerLabel) this._answerLabel.textContent = ui.answer;
    if (this.btnRec) this.btnRec.textContent = ui.record;
    if (this.btnStop) this.btnStop.textContent = ui.stop;
    if (this.btnSend) this.btnSend.textContent = ui.send;
    if (this.textInput) this.textInput.placeholder = ui.placeholder;
    if (this.state.status === UI_TEXT.en.idle || this.state.status === UI_TEXT.uk.idle) {
      this._setStatus(ui.idle);
    }
  }

  async _checkHealth() {
    const ui = this._ui();
    try {
      const r = await fetch(joinUrl(this.apiBase, "/health"), { method: "GET" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      if (this.state.status === UI_TEXT.en.idle || this.state.status === UI_TEXT.uk.idle) this._setStatus(ui.ready);
    } catch (e) {
      this._setStatus(ui.healthError + (e?.message || String(e)), true);
    }
  }

  _ensureAudioGraph() {
    if (this._audioCtx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this._audioCtx = new AudioCtx();
    this._analyser = this._audioCtx.createAnalyser();
    this._analyser.fftSize = 1024;
    this._timeData = new Uint8Array(this._analyser.fftSize);
    this._analyser.connect(this._audioCtx.destination);
  }

  async _unlockAudio() {
    // Must be called from a direct user gesture (click/tap) to ensure audio playback works reliably.
    try {
      this._ensureAudioGraph();
      if (this._audioCtx && this._audioCtx.state === "suspended") {
        await this._audioCtx.resume();
      }
    } catch (_) {
      // ignore; we’ll surface playback errors later if needed
    }
  }

  async _playWavUrl(url) {
    this._ensureAudioGraph();
    if (!this._audioCtx || !this._analyser) throw new Error("AudioContext not available");

    if (this._currentSource) {
      try {
        this._currentSource.stop();
      } catch (_) {}
      this._currentSource = null;
    }

    const res = await fetch(url, { method: "GET" });
    if (!res.ok) throw new Error(`Audio HTTP ${res.status}`);
    const buf = await res.arrayBuffer();

    const audioBuf = await this._audioCtx.decodeAudioData(buf.slice(0));
    const src = this._audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this._analyser);
    src.onended = () => {
      this.state.mouth = 0;
      if (this._currentSource === src) this._currentSource = null;
      if (this.state.status === UI_TEXT.en.speaking || this.state.status === UI_TEXT.uk.speaking) {
        this._setStatus(this._ui().ready);
      }
    };
    this._currentSource = src;
    src.start();
  }

  _sampleMouthFromAudio() {
    if (!this._analyser || !this._timeData) return 0;
    this._analyser.getByteTimeDomainData(this._timeData);
    let sum = 0;
    for (let i = 0; i < this._timeData.length; i++) {
      const v = (this._timeData[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / this._timeData.length);
    // scale + smooth
    const target = clamp01((rms - 0.02) / 0.18);
    this.state.mouth = this.state.mouth * 0.75 + target * 0.25;
    return this.state.mouth;
  }

  _init3d() {
    // If WebGL init fails, keep rendering the 2D fallback.
    try {
      this._renderer = new THREE.WebGLRenderer({
        canvas: this.canvas3d,
        antialias: true,
        alpha: true,
      });
      this._renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      this._renderer.setSize(this.canvas3d.width, this.canvas3d.height, false);

      this._scene = new THREE.Scene();

      this._camera = new THREE.PerspectiveCamera(30, this.canvas3d.width / this.canvas3d.height, 0.1, 100);
      // Framing tuned for human-like VRM full-body models
      this._camera.position.set(0, 1.40, 3.10);
      this._camera.lookAt(0, 1.35, 0);

      const hemi = new THREE.HemisphereLight(0xffffff, 0x334455, 0.95);
      this._scene.add(hemi);

      const dir = new THREE.DirectionalLight(0xffffff, 0.95);
      dir.position.set(2.5, 4.0, 2.0);
      this._scene.add(dir);

      // Always show a business-suitable 3D default avatar unless WebGL fails.
      this._defaultAvatar = this._createDefaultAvatar3D();
      this._scene.add(this._defaultAvatar.group);
      this._use3d = true;
      this.canvas3d.style.display = "block";
      this.canvas2d.style.display = "none";

      // If user provided a VRM URL, load it and replace the default avatar.
      this._loadVrmIfConfigured();
    } catch (e) {
      this._renderer = null;
      this._scene = null;
      this._camera = null;
      this._use3d = false;
      this.canvas3d.style.display = "none";
      this.canvas2d.style.display = "block";
      this._setStatus(this._ui().webglFallback, false);
    }
  }

  _setupAvatarPicker() {
    if (!this._avatarRow || !this._avatarSelect) return;

    const raw = (this.avatars || "").trim();
    const options = [{ label: "Hair Male", url: "/widget/models/vroid_cc0/hairsample_male.vrm" }];

    if (raw) {
      for (const part of raw.split(",")) {
        const s = part.trim();
        if (!s) continue;
        const [labelMaybe, urlMaybe] = s.split("|").map((x) => (x || "").trim());
        const url = urlMaybe || labelMaybe;
        const label = urlMaybe ? labelMaybe : `Custom (${options.length})`;
        if (url) options.push({ label, url });
      }
    }

    const seen = new Set();
    const finalOpts = options.filter((o) => {
      if (seen.has(o.url)) return false;
      seen.add(o.url);
      return true;
    });

    this._avatarSelect.innerHTML = "";
    for (const o of finalOpts) {
      const opt = document.createElement("option");
      opt.value = o.url;
      opt.textContent = o.label;
      this._avatarSelect.append(opt);
    }

    const current = (this.avatarUrl || "").trim() || "/widget/models/vroid_cc0/hairsample_male.vrm";
    this._avatarSelect.value = current;

    this._avatarSelect.onchange = () => {
      const v = (this._avatarSelect.value || "").trim();
      if (!v) return;
      this.setAttribute("avatar-url", v);
    };

    this._avatarRow.style.display = finalOpts.length > 1 ? "flex" : "none";
  }

  _applyNeutralPose(vrm) {
    const humanoid = vrm?.humanoid;
    if (!humanoid) return;

    const get = (name) =>
      humanoid.getNormalizedBoneNode?.(name) || humanoid.getRawBoneNode?.(name) || null;

    const lSh = get("leftShoulder");
    const rSh = get("rightShoulder");
    const lUp = get("leftUpperArm");
    const rUp = get("rightUpperArm");
    const lLo = get("leftLowerArm");
    const rLo = get("rightLowerArm");

    // Relax shoulders a bit
    if (lSh) {
      lSh.rotation.set(0, 0, 0);
      lSh.rotateZ(0.08);
    }
    if (rSh) {
      rSh.rotation.set(0, 0, 0);
      rSh.rotateZ(-0.08);
    }

    // Move upper arms down from T-pose
    if (lUp) {
      lUp.rotation.set(0, 0, 0);
      lUp.rotateZ(0.75);
      lUp.rotateX(0.10);
    }
    if (rUp) {
      rUp.rotation.set(0, 0, 0);
      rUp.rotateZ(-0.75);
      rUp.rotateX(0.10);
    }

    // Slight elbow bend + bring forearms inward
    if (lLo) {
      lLo.rotation.set(0, 0, 0);
      lLo.rotateZ(0.20);
      lLo.rotateX(0.18);
    }
    if (rLo) {
      rLo.rotation.set(0, 0, 0);
      rLo.rotateZ(-0.20);
      rLo.rotateX(0.18);
    }

    try {
      vrm.scene.updateMatrixWorld(true);
    } catch (_) {}
  }

  _createDefaultAvatar3D() {
    const group = new THREE.Group();
    group.position.set(0, 0, 0);

    // Materials (neutral, business-like)
    const skinMat = new THREE.MeshStandardMaterial({ color: 0xf2d3c2, roughness: 0.55, metalness: 0.0 });
    const hairMat = new THREE.MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.8, metalness: 0.0 });
    const suitMat = new THREE.MeshStandardMaterial({ color: 0x1f2a44, roughness: 0.65, metalness: 0.05 });
    const shirtMat = new THREE.MeshStandardMaterial({ color: 0xf5f7fb, roughness: 0.75, metalness: 0.0 });
    const tieMat = new THREE.MeshStandardMaterial({ color: 0x9a2d2d, roughness: 0.55, metalness: 0.05 });
    const eyeWhiteMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.2, metalness: 0.0 });
    const pupilMat = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.25, metalness: 0.0 });
    const mouthMat = new THREE.MeshStandardMaterial({ color: 0x2b1b1b, roughness: 0.9, metalness: 0.0 });

    // Body (bust)
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.55, 0.65, 6, 12), suitMat);
    torso.position.set(0, 0.65, 0);
    group.add(torso);

    const shirt = new THREE.Mesh(new THREE.CapsuleGeometry(0.40, 0.35, 6, 12), shirtMat);
    shirt.position.set(0, 0.82, 0.05);
    group.add(shirt);

    const tie = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.42, 18), tieMat);
    tie.position.set(0, 0.70, 0.23);
    tie.rotation.x = Math.PI;
    group.add(tie);

    // Head + neck
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.20, 0.22, 20), skinMat);
    neck.position.set(0, 1.18, 0);
    group.add(neck);

    const head = new THREE.Mesh(new THREE.SphereGeometry(0.48, 32, 24), skinMat);
    head.position.set(0, 1.62, 0);
    group.add(head);

    // Hair cap
    const hair = new THREE.Mesh(new THREE.SphereGeometry(0.49, 32, 24, 0, Math.PI * 2, 0, Math.PI * 0.58), hairMat);
    hair.position.copy(head.position).add(new THREE.Vector3(0, 0.04, 0));
    group.add(hair);

    // Eyes
    const eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.11, 18, 12), eyeWhiteMat);
    const eyeR = new THREE.Mesh(new THREE.SphereGeometry(0.11, 18, 12), eyeWhiteMat);
    eyeL.position.set(-0.17, 1.70, 0.38);
    eyeR.position.set(0.17, 1.70, 0.38);
    group.add(eyeL, eyeR);

    const pupilL = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 10), pupilMat);
    const pupilR = new THREE.Mesh(new THREE.SphereGeometry(0.045, 16, 10), pupilMat);
    pupilL.position.copy(eyeL.position).add(new THREE.Vector3(0, 0, 0.09));
    pupilR.position.copy(eyeR.position).add(new THREE.Vector3(0, 0, 0.09));
    group.add(pupilL, pupilR);

    // Mouth (an ellipse-like torus, scaled for open/close)
    const mouth = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.045, 10, 22), mouthMat);
    mouth.position.set(0, 1.47, 0.41);
    mouth.rotation.x = Math.PI / 2;
    group.add(mouth);

    // Slight face shading via a soft ambient occlusion proxy (cheap)
    const cheekL = new THREE.Mesh(new THREE.SphereGeometry(0.08, 16, 12), new THREE.MeshStandardMaterial({ color: 0xeab5b0, roughness: 0.9 }));
    const cheekR = cheekL.clone();
    cheekL.position.set(-0.25, 1.53, 0.36);
    cheekR.position.set(0.25, 1.53, 0.36);
    cheekL.material.transparent = true;
    cheekL.material.opacity = 0.25;
    cheekR.material = cheekL.material;
    group.add(cheekL, cheekR);

    return {
      group,
      head,
      eyeL,
      eyeR,
      pupilL,
      pupilR,
      mouth,
    };
  }

  _disposeVrm() {
    if (!this._vrm) return;
    const old = this._vrm;
    // Remove from scene graph first, so it disappears immediately.
    try {
      if (old.scene && old.scene.parent) old.scene.parent.remove(old.scene);
    } catch (_) {}
    try {
      if (VRMUtils?.deepDispose) VRMUtils.deepDispose(old.scene);
      else {
        old.scene.traverse((obj) => {
          if (obj.geometry) obj.geometry.dispose?.();
          if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            mats.forEach((m) => {
              // best-effort texture disposal
              Object.values(m).forEach((v) => v && v.isTexture && v.dispose?.());
              m.dispose?.();
            });
          }
        });
      }
    } catch (_) {
      // ignore
    }
    this._vrm = null;
    this._use3d = false;
  }

  _loadVrmIfConfigured() {
    if (!this._renderer || !this._scene) return;

    const url = (this.avatarUrl || "").trim() || "/widget/models/vroid_cc0/hairsample_male.vrm";
    if (!url) {
      this._disposeVrm();
      return;
    }

    const seq = ++this._vrmLoadSeq;
    this._vrmLoading = (async () => {
      try {
        this._setStatus(this._ui().loadingAvatar);
        this._disposeVrm();

        const loader = new GLTFLoader();
        loader.register((parser) => new VRMLoaderPlugin(parser));

        const gltf = await loader.loadAsync(url);
        if (seq !== this._vrmLoadSeq) return; // stale load (user selected another avatar)
        const vrm = gltf?.userData?.vrm;
        if (!vrm) throw new Error("VRM not found in loaded glTF");

        // VRM0 needs a special rotation to face forward in three.js
        try {
          VRMUtils?.rotateVRM0?.(vrm);
        } catch (_) {}

        this._vrm = vrm;
        // Replace default avatar visuals when VRM is loaded.
        if (this._defaultAvatar?.group) {
          this._scene.remove(this._defaultAvatar.group);
        }
        this._scene.add(vrm.scene);

        // initial pose/view
        vrm.scene.position.set(0, 0, 0);
        this._applyNeutralPose(vrm);

        this._use3d = true;
        this.canvas3d.style.display = "block";
        this.canvas2d.style.display = "none";
        this._setStatus(this._ui().ready);
      } catch (e) {
        if (seq !== this._vrmLoadSeq) return;
        this._disposeVrm();
        // Fall back to the default business avatar if VRM fails.
        if (this._defaultAvatar?.group && this._scene && !this._scene.children.includes(this._defaultAvatar.group)) {
          this._scene.add(this._defaultAvatar.group);
        }
        this._use3d = true;
        this.canvas3d.style.display = "block";
        this.canvas2d.style.display = "none";
        this._setStatus(this._ui().avatarLoadError + (e?.message || String(e)), true);
      } finally {
        if (this._vrmLoading && seq === this._vrmLoadSeq) this._vrmLoading = null;
      }
    })();
  }

  _applyVrmFace(dt) {
    const vrm = this._vrm;
    if (!vrm) return;

    // blink
    const blink = clamp01(this.state.blink);
    vrm.expressionManager?.setValue("blink", blink);

    // gaze (degrees)
    if (vrm.lookAt) {
      vrm.lookAt.yaw = this.state.gazeX * 18;
      vrm.lookAt.pitch = -this.state.gazeY * 12;
    }

    // mouth viseme (aa) driven by played audio amplitude
    const mouth = clamp01(this.state.mouth);
    vrm.expressionManager?.setValue("aa", mouth);

    vrm.update(dt);
  }

  async startRecording() {
    const ui = this._ui();
    try {
      await this._unlockAudio();
      this._setStatus(ui.microphoneRequest);
      this._micStream = await navigator.mediaDevices.getUserMedia({ audio: true });

      const candidates = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/ogg"];
      let mimeType = "";
      for (const c of candidates) {
        if (window.MediaRecorder && MediaRecorder.isTypeSupported(c)) {
          mimeType = c;
          break;
        }
      }

      this._recChunks = [];
      this._recorder = new MediaRecorder(this._micStream, mimeType ? { mimeType } : undefined);
      this._recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this._recChunks.push(e.data);
      };
      this._recorder.onstop = () => this._onRecordingStopped();

      this._recorder.start();
      this.btnRec.disabled = true;
      this.btnStop.disabled = false;
      this._setStatus(ui.recording);
    } catch (e) {
      this._setStatus(ui.microphoneError + (e?.message || String(e)), true);
      this.btnRec.disabled = false;
      this.btnStop.disabled = true;
    }
  }

  stopRecording() {
    if (!this._recorder) return;
    try {
      // user gesture happens here: unlock audio so later playback is not blocked/silent
      void this._unlockAudio();
      this._recorder.stop();
    } catch (_) {}
    this.btnStop.disabled = true;
    this._setStatus(this._ui().processing);
  }

  async _onRecordingStopped() {
    const ui = this._ui();
    try {
      const blob = new Blob(this._recChunks, { type: this._recorder?.mimeType || "audio/webm" });
      const ext = blob.type.includes("ogg") ? "ogg" : blob.type.includes("webm") ? "webm" : "dat";

      if (this._micStream) {
        this._micStream.getTracks().forEach((t) => t.stop());
        this._micStream = null;
      }

      const fd = new FormData();
      fd.append("audio", blob, `recording.${ext}`);
      fd.append("language", this.language);

      this._setStatus(ui.transcribingThinking);
      const r = await fetch(joinUrl(this.apiBase, "/v1/voice"), { method: "POST", body: fd });

      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data?.detail || `HTTP ${r.status}`);

      this.state.transcript = data.transcript || "";
      this.state.answer = data.answer || "";
      this.transcriptEl.textContent = this.state.transcript;
      this.answerEl.textContent = this.state.answer;

      const hdr = r.headers?.get?.("server-timing") || "";
      const m = (data && data.metrics_ms) || parseServerTiming(hdr);
      const mText = formatMetricsMs(m);

      const audioUrl = joinUrl(this.apiBase, data.audio_url);
      // Ensure audio is actually unlocked/resumed right before playback.
      await this._unlockAudio();
      if (this._audioCtx && this._audioCtx.state !== "running") {
        this._setStatus(
          ui.audioBlocked + (mText ? ` (${mText})` : ""),
          true
        );
      } else {
        this._setStatus(this._statusWithMetrics(ui.speaking, mText));
      }
      await this._playWavUrl(audioUrl);
      this.btnRec.disabled = false;
    } catch (e) {
      this._setStatus(ui.voiceError + (e?.message || String(e)), true);
      this.btnRec.disabled = false;
    } finally {
      this._recorder = null;
      this._recChunks = [];
      this.btnStop.disabled = true;
    }
  }

  async sendText() {
    const ui = this._ui();
    const text = (this.textInput.value || "").trim();
    if (!text) return;

    this.textInput.value = "";
    this._setStatus(ui.thinking);
    try {
      await this._unlockAudio();
      const r = await fetch(joinUrl(this.apiBase, "/v1/chat"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language: this.language }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data?.detail || `HTTP ${r.status}`);

      this.state.transcript = text;
      this.state.answer = data.answer || "";
      this.transcriptEl.textContent = this.state.transcript;
      this.answerEl.textContent = this.state.answer;

      const hdr = r.headers?.get?.("server-timing") || "";
      const m = (data && data.metrics_ms) || parseServerTiming(hdr);
      const mText = formatMetricsMs(m);
      this._setStatus(this._statusWithMetrics(ui.ready, mText));
    } catch (e) {
      this._setStatus(ui.chatError + (e?.message || String(e)), true);
    }
  }

  _loop() {
    const t = performance.now();
    const dt = Math.min(0.05, (t - this._lastT) / 1000);
    this._lastT = t;

    // idle gaze + blink
    if (Math.random() < dt * 0.25) this.state.gazeX = (Math.random() * 2 - 1) * 0.35;
    if (Math.random() < dt * 0.25) this.state.gazeY = (Math.random() * 2 - 1) * 0.22;
    if (Math.random() < dt * 0.15) this.state.blink = 1.0;
    this.state.blink = Math.max(0, this.state.blink - dt * 6);

    // mouth from audio if speaking (driven by Web Audio analyser)
    if (this._currentSource) this._sampleMouthFromAudio();
    else this.state.mouth = this.state.mouth * 0.9;

    if (this._use3d && this._renderer && this._scene && this._camera) {
      if (this._vrm) {
        this._applyVrmFace(dt);
      } else if (this._defaultAvatar) {
        const b = clamp01(this.state.blink);
        const m = clamp01(this.state.mouth);

        // Pupils (gaze)
        const gx = this.state.gazeX * 0.04;
        const gy = this.state.gazeY * 0.03;
        this._defaultAvatar.pupilL.position.x = this._defaultAvatar.eyeL.position.x + gx;
        this._defaultAvatar.pupilR.position.x = this._defaultAvatar.eyeR.position.x + gx;
        this._defaultAvatar.pupilL.position.y = this._defaultAvatar.eyeL.position.y + gy;
        this._defaultAvatar.pupilR.position.y = this._defaultAvatar.eyeR.position.y + gy;
        this._defaultAvatar.pupilL.position.z = this._defaultAvatar.eyeL.position.z + 0.09;
        this._defaultAvatar.pupilR.position.z = this._defaultAvatar.eyeR.position.z + 0.09;

        // Blink: scale eye whites in Y (simple but effective)
        const open = Math.max(0.08, 1 - b * 0.92);
        this._defaultAvatar.eyeL.scale.y = open;
        this._defaultAvatar.eyeR.scale.y = open;
        this._defaultAvatar.pupilL.scale.y = open;
        this._defaultAvatar.pupilR.scale.y = open;

        // Mouth open/close (scale torus thickness + vertical scale)
        this._defaultAvatar.mouth.scale.y = 0.55 + m * 1.05;
        this._defaultAvatar.mouth.scale.x = 0.95 + m * 0.12;
      }

      this._renderer.render(this._scene, this._camera);
    } else {
      this._draw2d();
    }

    this._raf = requestAnimationFrame(() => this._loop());
  }

  _draw2d() {
    const c = this.ctx2d;
    if (!c) return;
    const W = this.canvas2d.width;
    const H = this.canvas2d.height;

    c.clearRect(0, 0, W, H);

    // face outline
    c.lineWidth = 6;
    c.strokeStyle = "rgba(0,0,0,0.75)";
    c.fillStyle = "rgba(255,255,255,0.8)";
    c.beginPath();
    c.arc(W / 2, H * 0.43, 210, 0, Math.PI * 2);
    c.fill();
    c.stroke();

    // eyes
    const eyeY = H * 0.35;
    const ex = 88;
    const ey = 54;
    const leftX = W * 0.34;
    const rightX = W * 0.66;

    const drawEye = (cx) => {
      const b = clamp01(this.state.blink);
      const px = cx + this.state.gazeX * 28;
      const py = eyeY + this.state.gazeY * 18;

      // Draw contents clipped to the eye ellipse, so nothing can overlap the other eye.
      c.save();
      c.beginPath();
      c.ellipse(cx, eyeY, ex, ey, 0, 0, Math.PI * 2);
      c.clip();

      // sclera
      c.fillStyle = "rgba(255,255,255,0.95)";
      c.fillRect(cx - ex - 20, eyeY - ey - 20, ex * 2 + 40, ey * 2 + 40);

      // pupil
      c.fillStyle = "rgba(0,0,0,0.85)";
      c.beginPath();
      c.arc(px, py, 16, 0, Math.PI * 2);
      c.fill();

      // highlight
      c.fillStyle = "rgba(255,255,255,0.65)";
      c.beginPath();
      c.arc(px - 6, py - 7, 4, 0, Math.PI * 2);
      c.fill();

      // blink eyelids (close from top and bottom)
      if (b > 0) {
        c.fillStyle = "rgba(255,255,255,1)";
        const topH = ey * b;
        const botH = ey * b;
        c.fillRect(cx - ex - 20, eyeY - ey - 20, ex * 2 + 40, topH + 20);
        c.fillRect(cx - ex - 20, eyeY + ey - botH, ex * 2 + 40, botH + 20);
      }

      c.restore();

      // outline (after clip)
      c.lineWidth = 5;
      c.strokeStyle = "rgba(0,0,0,0.8)";
      c.beginPath();
      c.ellipse(cx, eyeY, ex, ey, 0, 0, Math.PI * 2);
      c.stroke();
    };

    drawEye(leftX);
    drawEye(rightX);

    // mouth
    const m = clamp01(this.state.mouth);
    c.lineWidth = 6;
    c.strokeStyle = "rgba(0,0,0,0.8)";
    c.beginPath();
    c.ellipse(W / 2, H * 0.60, 92, 12 + m * 76, 0, 0, Math.PI * 2);
    c.stroke();

    // subtle cheeks
    c.fillStyle = "rgba(255, 120, 120, 0.08)";
    c.beginPath();
    c.arc(W * 0.30, H * 0.50, 36, 0, Math.PI * 2);
    c.fill();
    c.beginPath();
    c.arc(W * 0.70, H * 0.50, 36, 0, Math.PI * 2);
    c.fill();
  }
}

customElements.define("campus-avatar", CampusAvatar);
