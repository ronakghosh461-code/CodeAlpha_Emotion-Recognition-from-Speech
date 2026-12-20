"""Interactive Web Demo for Speech Emotion Recognition (v2 — mic-robust CMVN + live meter + samples).

Supports:
  - Uploading .wav / .flac / .ogg audio files
  - Recording live speech directly from the browser microphone (muted feedback + live volume meter)
  - One-click unseen RAVDESS test samples to verify predictions immediately
  - Audio quality warnings (too quiet, too short, high background noise)
  - Viewing predicted emotion, full probability distribution, trimmed waveform, and CMVN MFCCs
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np

from src.config import HOP_LENGTH, N_FFT, N_MFCC, OUTPUTS_DIR, RAVDESS_DIR, SAMPLE_RATE
from src.features import extract_v3_mfcc_tensor, trim_speech_adaptive
from src.predict import EmotionPredictor

# Built-in unseen test speaker samples (Actors 21-24 — NEVER seen during training!)
SAMPLE_FILES: dict[str, Path] = {
    "happy": RAVDESS_DIR / "Actor_22" / "03-01-03-02-01-01-22.wav",
    "angry": RAVDESS_DIR / "Actor_21" / "03-01-05-02-01-01-21.wav",
    "sad": RAVDESS_DIR / "Actor_23" / "03-01-04-02-01-01-23.wav",
    "disgust": RAVDESS_DIR / "Actor_24" / "03-01-07-02-01-01-24.wav",
    "surprised": RAVDESS_DIR / "Actor_22" / "03-01-08-02-01-01-22.wav",
    "neutral": RAVDESS_DIR / "Actor_21" / "03-01-01-01-01-01-21.wav",
}

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Speech Emotion Recognition</title>
<style>
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --card-border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top left, #1e293b, #0f172a 55%);
    color: var(--text);
    min-height: 100vh;
    padding: 28px 20px;
  }
  .container { max-width: 980px; margin: 0 auto; }
  header { text-align: center; margin-bottom: 24px; }
  header h1 {
    font-size: 2rem; font-weight: 800; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38bdf8, #a78bfa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  header p { color: var(--muted); margin-top: 6px; font-size: 0.96rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 780px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 16px; padding: 22px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
  }
  .card h2 { font-size: 1.05rem; margin-bottom: 14px; color: #e2e8f0; }
  .dropzone {
    border: 2px dashed #475569; border-radius: 12px; padding: 20px;
    text-align: center; cursor: pointer; transition: 0.2s;
    background: rgba(15, 23, 42, 0.5);
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
  .dropzone input { display: none; }
  .btn-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
  button {
    border: none; border-radius: 10px; padding: 10px 14px;
    font-weight: 600; font-size: 0.9rem; cursor: pointer; transition: 0.15s;
  }
  .btn-primary { background: var(--accent); color: #0f172a; flex: 1; }
  .btn-primary:hover { filter: brightness(1.1); }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-rec { background: #334155; color: #f8fafc; }
  .btn-rec.recording { background: var(--danger); color: #fff; animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  select {
    background: #0f172a; color: var(--text); border: 1px solid #475569;
    border-radius: 8px; padding: 8px 10px; font-size: 0.86rem;
  }
  .samples-label { margin-top: 14px; font-size: 0.8rem; color: var(--muted); }
  .sample-row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .btn-sample {
    background: #0f172a; color: #e2e8f0; border: 1px solid #475569;
    padding: 5px 10px; border-radius: 99px; font-size: 0.78rem; font-weight: 600;
  }
  .btn-sample:hover { border-color: var(--accent); color: var(--accent); }
  .meter-wrap {
    margin-top: 10px; height: 8px; background: #0f172a; border-radius: 99px;
    overflow: hidden; display: none; border: 1px solid #334155;
  }
  .meter-bar { height: 100%; width: 0%; background: linear-gradient(90deg, #10b981, #f59e0b, #ef4444); transition: width 0.08s; }
  .audio-preview { margin-top: 12px; width: 100%; display: none; }
  .status { margin-top: 10px; font-size: 0.86rem; color: var(--muted); min-height: 1.2em; }
  .warn-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px; font-size: 0.84rem;
    background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.45);
    color: #fde68a; display: none;
  }
  .result-hero {
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(15, 23, 42, 0.65); border-radius: 12px; padding: 16px 18px;
    margin-bottom: 14px; border: 1px solid #334155;
  }
  .emo-label { font-size: 1.8rem; font-weight: 800; text-transform: capitalize; }
  .emo-conf { font-size: 1.15rem; font-weight: 700; color: var(--accent-2); }
  .bar-item { margin-bottom: 9px; }
  .bar-head { display: flex; justify-content: space-between; font-size: 0.86rem; margin-bottom: 3px; text-transform: capitalize; }
  .bar-track { height: 9px; background: #0f172a; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; transition: width 0.35s ease; }
  .votes { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .vote-pill {
    font-size: 0.78rem; padding: 4px 10px; border-radius: 99px;
    background: rgba(15, 23, 42, 0.8); border: 1px solid #334155;
  }
  .plot-card { margin-top: 20px; }
  .plot-card img { width: 100%; border-radius: 10px; display: block; background: #fff; }
  .metrics-banner {
    margin-top: 18px; display: flex; gap: 10px; flex-wrap: wrap;
    font-size: 0.82rem; color: var(--muted); justify-content: center;
  }
  .metrics-banner span {
    background: var(--card); border: 1px solid var(--card-border);
    padding: 6px 12px; border-radius: 99px;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Speech Emotion Recognition</h1>
    <p>Mic-robust <strong>2D SE-CNN (CMVN)</strong> &bull; Adaptive VAD &bull; 40 MFCCs + &Delta; + &Delta;&Delta;</p>
  </header>

  <div class="grid">
    <div class="card">
      <h2>1. Provide Speech Audio</h2>
      <div class="dropzone" id="dropzone">
        <input type="file" id="fileInput" accept=".wav,.mp3,.flac,.ogg,audio/*" />
        <p style="font-size:1rem;font-weight:600;">Drop an audio file here or click to browse</p>
        <p style="font-size:0.82rem;color:#94a3b8;margin-top:5px;">WAV / MP3 / FLAC / OGG &bull; auto sliding-window for long files</p>
      </div>
      <div class="btn-row">
        <button class="btn-rec" id="recBtn" type="button">&#9679; Record Mic</button>
        <select id="modeSelect" title="Model mode">
          <option value="v3" selected>2D SE-CNN v3 (117 Speakers, 6 Emotions)</option>
          <option value="cnn">2D SE-CNN (Best)</option>
          <option value="bilstm">BiLSTM + Attn (RAVDESS 8-class)</option>
          <option value="crnn">CRNN (RAVDESS 8-class)</option>
        </select>
        <button class="btn-primary" id="predictBtn" type="button" disabled>Analyze</button>
      </div>
      <div class="meter-wrap" id="meterWrap"><div class="meter-bar" id="meterBar"></div></div>
      <audio id="audioPlayer" class="audio-preview" controls></audio>
      <div class="samples-label">Quick test (unseen studio speakers — click to analyze):</div>
      <div class="sample-row">
        <button class="btn-sample" type="button" onclick="runSample('happy')">Happy</button>
        <button class="btn-sample" type="button" onclick="runSample('angry')">Angry</button>
        <button class="btn-sample" type="button" onclick="runSample('sad')">Sad</button>
        <button class="btn-sample" type="button" onclick="runSample('disgust')">Disgust</button>
        <button class="btn-sample" type="button" onclick="runSample('neutral')">Neutral</button>
      </div>
      <div class="status" id="status">Ready. Upload a file, record your voice, or click a test sample.</div>
      <div class="warn-box" id="warnBox"></div>
    </div>

    <div class="card">
      <h2>2. Predicted Emotion</h2>
      <div class="result-hero">
        <div>
          <div style="font-size:0.78rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.06em;">Top Emotion</div>
          <div class="emo-label" id="topEmotion">&mdash;</div>
        </div>
        <div class="emo-conf" id="topConf"></div>
      </div>
      <div id="probBars"></div>
      <div class="votes" id="votes"></div>
    </div>
  </div>

  <div class="card plot-card" id="plotCard" style="display:none;">
    <h2>3. Signal Processing Diagnostics (Active Speech &amp; CMVN MFCCs)</h2>
    <img id="diagPlot" alt="Waveform and MFCC spectrogram" />
  </div>

  <div class="metrics-banner" id="metricsBanner"></div>
</div>

<script>
const COLORS = {
  neutral: '#64748b', calm: '#0ea5e9', happy: '#f59e0b', sad: '#3b82f6',
  angry: '#ef4444', fearful: '#8b5cf6', disgust: '#10b981', surprised: '#ec4899'
};

let currentBlob = null;
let currentName = 'recording.wav';
let isRecording = false;
let mediaStream = null, audioCtx = null, processor = null, zeroGain = null, pcmChunks = [], recSampleRate = 22050;

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const predictBtn = document.getElementById('predictBtn');
const recBtn = document.getElementById('recBtn');
const audioPlayer = document.getElementById('audioPlayer');
const statusEl = document.getElementById('status');
const warnBox = document.getElementById('warnBox');
const meterWrap = document.getElementById('meterWrap');
const meterBar = document.getElementById('meterBar');

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) setAudioFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) setAudioFile(fileInput.files[0]);
});

function setAudioFile(file) {
  currentBlob = file;
  currentName = file.name || 'audio.wav';
  audioPlayer.src = URL.createObjectURL(file);
  audioPlayer.style.display = 'block';
  predictBtn.disabled = false;
  warnBox.style.display = 'none';
  statusEl.textContent = `Loaded: ${currentName} (${(file.size / 1024).toFixed(1)} KB)`;
}

function encodeWAV(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE'); writeStr(12, 'fmt '); view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([view], { type: 'audio/wav' });
}

recBtn.addEventListener('click', async () => {
  if (!isRecording) {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      recSampleRate = audioCtx.sampleRate;
      const src = audioCtx.createMediaStreamSource(mediaStream);
      processor = audioCtx.createScriptProcessor(4096, 1, 1);
      zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0;
      pcmChunks = [];
      processor.onaudioprocess = e => {
        const ch = e.inputBuffer.getChannelData(0);
        pcmChunks.push(new Float32Array(ch));
        let sum = 0;
        for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
        const rms = Math.sqrt(sum / ch.length);
        meterBar.style.width = Math.min(100, Math.round(rms * 350)) + '%';
      };
      src.connect(processor);
      processor.connect(zeroGain);
      zeroGain.connect(audioCtx.destination);
      isRecording = true;
      meterWrap.style.display = 'block';
      recBtn.classList.add('recording');
      recBtn.textContent = '■ Stop Recording';
      statusEl.textContent = 'Recording... speak clearly for 2-4 seconds, then click Stop.';
    } catch (err) {
      statusEl.textContent = 'Microphone error: ' + err.message;
    }
  } else {
    isRecording = false;
    meterWrap.style.display = 'none';
    meterBar.style.width = '0%';
    recBtn.classList.remove('recording');
    recBtn.textContent = '● Record Mic';
    if (processor) processor.disconnect();
    if (zeroGain) zeroGain.disconnect();
    if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
    if (audioCtx) await audioCtx.close();
    const total = pcmChunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const c of pcmChunks) { merged.set(c, offset); offset += c.length; }
    const wavBlob = encodeWAV(merged, recSampleRate);
    setAudioFile(new File([wavBlob], 'mic_recording.wav', { type: 'audio/wav' }));
    predictBtn.click();
  }
});

async function runSample(emo) {
  statusEl.textContent = `Loading unseen "${emo}" sample...`;
  warnBox.style.display = 'none';
  try {
    const res = await fetch('/api/sample/' + encodeURIComponent(emo));
    if (!res.ok) throw new Error('Sample not found');
    const blob = await res.blob();
    setAudioFile(new File([blob], `sample_${emo}.wav`, { type: 'audio/wav' }));
    predictBtn.click();
  } catch (err) {
    statusEl.textContent = 'Error loading sample: ' + err.message;
  }
}

predictBtn.addEventListener('click', async () => {
  if (!currentBlob) return;
  predictBtn.disabled = true;
  statusEl.textContent = 'Trimming speech, applying CMVN, running inference...';
  try {
    const arr = await currentBlob.arrayBuffer();
    const bytes = new Uint8Array(arr);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 8192) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    }
    const b64 = btoa(bin);
    const mode = document.getElementById('modeSelect').value;
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: currentName, mode, audio_b64: b64 })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    renderResult(data);
    const dur = data.audio_stats.trimmed_duration_sec.toFixed(2);
    const snr = data.audio_stats.snr_est_db !== undefined ? `, est SNR ${data.audio_stats.snr_est_db.toFixed(1)} dB` : '';
    const win = data.windows_analyzed ? `, ${data.windows_analyzed} window(s)` : '';
    statusEl.textContent = `Done (${data.mode.toUpperCase()} / ${data.feature_version}, speech ${dur}s${win}${snr}).`;
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  } finally {
    predictBtn.disabled = false;
  }
});

function renderResult(data) {
  const top = document.getElementById('topEmotion');
  top.textContent = data.predicted_emotion;
  top.style.color = COLORS[data.predicted_emotion] || '#f8fafc';
  document.getElementById('topConf').textContent = `${(data.confidence * 100).toFixed(1)}%`;

  if (data.warnings && data.warnings.length) {
    warnBox.textContent = '⚠ ' + data.warnings.join(' ');
    warnBox.style.display = 'block';
  } else {
    warnBox.style.display = 'none';
  }

  const bars = document.getElementById('probBars');
  bars.innerHTML = '';
  for (const [emo, p] of Object.entries(data.probabilities)) {
    const pct = (p * 100).toFixed(1);
    const col = COLORS[emo] || '#38bdf8';
    bars.innerHTML += `
      <div class="bar-item">
        <div class="bar-head"><span>${emo}</span><span>${pct}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
      </div>`;
  }

  const votes = document.getElementById('votes');
  votes.innerHTML = '';
  for (const [arch, v] of Object.entries(data.per_model)) {
    votes.innerHTML += `<span class="vote-pill"><strong>${arch.toUpperCase()}</strong>: ${v.emotion} (${(v.confidence*100).toFixed(0)}%)</span>`;
  }

  if (data.plot_b64) {
    document.getElementById('diagPlot').src = 'data:image/png;base64,' + data.plot_b64;
    document.getElementById('plotCard').style.display = 'block';
  }
}

fetch('/api/summary').then(r => r.ok ? r.json() : null).then(s => {
  if (!s) return;
  if (s.multicorpus_v3) {
    const v3 = s.multicorpus_v3;
    document.getElementById('metricsBanner').innerHTML = `
      <span>RAVDESS + CREMA-D + TESS (${v3.total_speakers} speakers, ${v3.classes.length} emotions)</span>
      <span>Unseen Test Acc: ${(v3.combined_accuracy*100).toFixed(1)}% (F1 ${v3.combined_macro_f1.toFixed(2)})</span>
      <span>RAVDESS Unseen: ${(v3.ravdess_unseen_accuracy*100).toFixed(1)}%</span>
      <span>CREMA-D Unseen: ${(v3.cremad_unseen_accuracy*100).toFixed(1)}%</span>
      <span>Noisy Mic Sim: ${(v3.mic_sim_accuracy*100).toFixed(1)}%</span>`;
  } else if (s.robust_v2) {
    const v2 = s.robust_v2;
    document.getElementById('metricsBanner').innerHTML = `
      <span>Dataset: ${s.dataset.toUpperCase()} (${s.classes.length} emotions)</span>
      <span>Model: 2D SE-CNN v2 (CMVN)</span>
      <span>Clean Unseen Acc: ${(v2.clean_accuracy*100).toFixed(1)}%</span>
      <span>Simulated Mic Acc: ${(v2.mic_sim_accuracy*100).toFixed(1)}%</span>`;
  } else if (s.models && s.models[s.best_overall_model]) {
    const m = s.models[s.best_overall_model];
    document.getElementById('metricsBanner').innerHTML = `
      <span>Dataset: ${s.dataset.toUpperCase()} (${s.classes.length} emotions)</span>
      <span>Best Model: ${s.best_overall_model}</span>
      <span>Unseen-Speaker Acc: ${(m.accuracy*100).toFixed(1)}%</span>`;
  }
}).catch(() => {});
</script>
</body>
</html>
"""


def render_diagnostic_plot_b64(audio_path: Path) -> str:
    y_raw, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    y_trim, _ = trim_speech_adaptive(y_raw, sr=SAMPLE_RATE)
    cmvn_tensor = extract_v3_mfcc_tensor(y_trim, target_frames=108)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.0), dpi=120)
    librosa.display.waveshow(y_trim, sr=SAMPLE_RATE, ax=axes[0], color="#2563eb", alpha=0.85)
    axes[0].set_title("Active Speech Waveform (Noise-Adaptive VAD)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(alpha=0.25)

    img = librosa.display.specshow(
        cmvn_tensor[0], x_axis="time", sr=SAMPLE_RATE, hop_length=HOP_LENGTH, ax=axes[1], cmap="coolwarm", vmin=-3, vmax=3
    )
    axes[1].set_title("40 CMVN MFCCs (Normalized for Mic/Room)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("MFCC bin")
    fig.colorbar(img, ax=axes[1], format="%+.1f", fraction=0.046, pad=0.04)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SERRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/summary":
            p = OUTPUTS_DIR / "metrics_summary.json"
            if p.exists():
                self._send_json(json.loads(p.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "No summary yet"}, status=404)
        elif self.path.startswith("/api/sample/"):
            emo = self.path.split("/api/sample/", 1)[1].split("?", 1)[0].lower()
            sample_path = SAMPLE_FILES.get(emo)
            if sample_path and sample_path.exists():
                data = sample_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._send_json({"error": f"Unknown sample '{emo}'"}, status=404)
        else:
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            audio_bytes = base64.b64decode(payload["audio_b64"])
            filename = payload.get("filename", "audio.wav")
            mode = payload.get("mode", "cnn")
            suffix = Path(filename).suffix or ".wav"

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            try:
                predictor = EmotionPredictor(mode=mode)
                result = predictor.predict(tmp_path)
                result["plot_b64"] = render_diagnostic_plot_b64(tmp_path)
                self._send_json(result)
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def log_message(self, format, *args):
        print(f"[Web] {args[0]}")


def main():
    port = int(os.environ.get("SER_PORT", "7860"))
    server = ThreadingHTTPServer(("127.0.0.1", port), SERRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print("=" * 56)
    print(f"Speech Emotion Recognition Web App running at {url}")
    print("Press Ctrl+C to stop.")
    print("=" * 56)
    if os.environ.get("SER_NO_BROWSER", "0") != "1":
        Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
