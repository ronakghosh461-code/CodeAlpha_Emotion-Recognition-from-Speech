/**
 * Pure JavaScript Speech Signal Processing (matches Python librosa v3 pipeline).
 * Computes: adaptive silence trimming, pre-emphasis, STFT (Hann 1024 / hop 512),
 * 128-bin Slaney Mel filterbank, 40-bin DCT-II MFCCs, Delta & Delta-Delta,
 * hybrid dual-normalization (v3), and energy-weighted sliding windows.
 */

export const SAMPLE_RATE = 22050;
export const N_FFT = 1024;
export const HOP_LENGTH = 512;
export const N_MELS = 128;
export const N_MFCC = 40;
export const TARGET_FRAMES = 108;

// Precompute periodic Hann window (matches scipy/librosa default fftbins=True)
const HANN_WIN = new Float32Array(N_FFT);
for (let n = 0; n < N_FFT; n++) {
  HANN_WIN[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / N_FFT));
}

// Precompute Slaney Mel filterbank (128 x 513) matching librosa.filters.mel(sr=22050, n_fft=1024)
function hzToMelSlaney(hz) {
  const fMin = 0.0;
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : (hz - fMin) / fSp;
}

function melToHzSlaney(mel) {
  const fMin = 0.0;
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : fMin + fSp * mel;
}

const N_BINS = N_FFT / 2 + 1; // 513
const MEL_BASIS = (() => {
  const melMin = hzToMelSlaney(0.0);
  const melMax = hzToMelSlaney(SAMPLE_RATE / 2.0);
  const melPts = new Float64Array(N_MELS + 2);
  const hzPts = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    melPts[i] = melMin + ((melMax - melMin) * i) / (N_MELS + 1);
    hzPts[i] = melToHzSlaney(melPts[i]);
  }
  const fftFreqs = new Float64Array(N_BINS);
  for (let k = 0; k < N_BINS; k++) {
    fftFreqs[k] = (k * SAMPLE_RATE) / N_FFT;
  }
  const weights = new Float32Array(N_MELS * N_BINS);
  for (let m = 0; m < N_MELS; m++) {
    const fLeft = hzPts[m];
    const fCenter = hzPts[m + 1];
    const fRight = hzPts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    for (let k = 0; k < N_BINS; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / (fCenter - fLeft);
      const upper = (fRight - f) / (fRight - fCenter);
      const w = Math.max(0.0, Math.min(lower, upper)) * enorm;
      weights[m * N_BINS + k] = w;
    }
  }
  return weights;
})();

// Precompute ortho DCT-II matrix (40 x 128)
const DCT_MAT = (() => {
  const mat = new Float32Array(N_MFCC * N_MELS);
  for (let k = 0; k < N_MFCC; k++) {
    const scale = k === 0 ? Math.sqrt(1.0 / N_MELS) : Math.sqrt(2.0 / N_MELS);
    for (let n = 0; n < N_MELS; n++) {
      mat[k * N_MELS + n] = scale * Math.cos((Math.PI * k * (n + 0.5)) / N_MELS);
    }
  }
  return mat;
})();

// Fast in-place Radix-2 Cooley-Tukey FFT (N must be power of 2)
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2.0 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0, wIm = 0.0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
}

export function resampleTo22050Mono(audioBuffer) {
  const sr = audioBuffer.sampleRate;
  const nCh = audioBuffer.numberOfChannels;
  const len = audioBuffer.length;
  const mono = new Float32Array(len);
  for (let c = 0; c < nCh; c++) {
    const ch = audioBuffer.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += ch[i] / nCh;
  }
  if (sr === SAMPLE_RATE) return mono;

  const targetLen = Math.max(1, Math.round((len * SAMPLE_RATE) / sr));
  const out = new Float32Array(targetLen);
  const ratio = (len - 1) / Math.max(1, targetLen - 1);
  for (let i = 0; i < targetLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = mono[idx];
    const b = idx + 1 < len ? mono[idx + 1] : a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function percentile(arr, p) {
  const sorted = Float32Array.from(arr).sort();
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

export function trimSpeechAdaptive(y) {
  if (!y || y.length === 0) {
    return { yTrim: new Float32Array(SAMPLE_RATE / 2), stats: { raw_duration_sec: 0, trimmed_duration_sec: 0, rms: 0, snr_est_db: 0, is_silent: 1 } };
  }
  let mean = 0;
  for (let i = 0; i < y.length; i++) mean += y[i];
  mean /= y.length;

  const centered = new Float32Array(y.length);
  let peak = 0;
  for (let i = 0; i < y.length; i++) {
    const v = y[i] - mean;
    centered[i] = v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }

  const rawDuration = y.length / SAMPLE_RATE;
  if (peak < 1e-5) {
    return { yTrim: new Float32Array(SAMPLE_RATE / 2), stats: { raw_duration_sec: rawDuration, trimmed_duration_sec: 0, rms: 0, snr_est_db: 0, is_silent: 1 } };
  }

  const frameLen = 1024, hop = 256;
  const nFrames = Math.max(1, Math.floor((centered.length - frameLen) / hop) + 1);
  const rmsFrames = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let s = 0;
    const end = Math.min(centered.length, start + frameLen);
    for (let i = start; i < end; i++) s += centered[i] * centered[i];
    rmsFrames[f] = Math.sqrt(s / Math.max(1, end - start));
  }

  const noiseFloor = percentile(rmsFrames, 12) + 1e-7;
  const peakRms = percentile(rmsFrames, 96) + 1e-7;
  const snrEstDb = 20.0 * Math.log10(peakRms / noiseFloor);
  const thresh = Math.max(noiseFloor * 2.2, peakRms * 0.10);

  let firstActive = -1, lastActive = -1, activeCount = 0;
  for (let f = 0; f < nFrames; f++) {
    if (rmsFrames[f] >= thresh) {
      if (firstActive === -1) firstActive = f;
      lastActive = f;
      activeCount++;
    }
  }

  let yTrim = centered;
  if (activeCount >= 4) {
    const padSamp = Math.floor(0.08 * SAMPLE_RATE);
    const sIdx = Math.max(0, firstActive * hop - padSamp);
    const eIdx = Math.min(centered.length, (lastActive + 1) * hop + padSamp);
    if (eIdx - sIdx >= Math.floor(0.35 * SAMPLE_RATE)) {
      yTrim = centered.subarray(sIdx, eIdx);
    }
  }

  let trimPeak = 0;
  for (let i = 0; i < yTrim.length; i++) {
    const av = Math.abs(yTrim[i]);
    if (av > trimPeak) trimPeak = av;
  }
  const out = new Float32Array(yTrim.length);
  const scale = trimPeak > 1e-6 ? 0.90 / trimPeak : 1.0;
  let sq = 0;
  for (let i = 0; i < yTrim.length; i++) {
    out[i] = yTrim[i] * scale;
    sq += out[i] * out[i];
  }
  const rms = Math.sqrt(sq / Math.max(1, out.length));

  return {
    yTrim: out,
    stats: {
      raw_duration_sec: rawDuration,
      trimmed_duration_sec: out.length / SAMPLE_RATE,
      rms,
      snr_est_db: snrEstDb,
      is_silent: rms < 1e-4 ? 1 : 0,
    },
  };
}

export function makeWindows(y, winSec = 2.5, hopSec = 1.25) {
  const winLen = Math.floor(winSec * SAMPLE_RATE);
  const hopLen = Math.floor(hopSec * SAMPLE_RATE);
  if (y.length <= Math.floor(winLen * 1.15)) return [y];

  const windows = [];
  for (let start = 0; start <= y.length - winLen; start += hopLen) {
    const chunk = y.subarray(start, start + winLen);
    let sq = 0;
    for (let i = 0; i < chunk.length; i++) sq += chunk[i] * chunk[i];
    if (Math.sqrt(sq / chunk.length) > 1e-4) windows.push(chunk);
  }
  if (y.length >= winLen) {
    const tail = y.subarray(y.length - winLen);
    let sq = 0;
    for (let i = 0; i < tail.length; i++) sq += tail[i] * tail[i];
    if (Math.sqrt(sq / tail.length) > 1e-4 && windows.length === 0) {
      windows.push(tail);
    }
  }
  return windows.length > 0 ? windows : [y];
}

function computeDelta(mat, nRows, nFrames, order) {
  // Exact width=9 Savitzky-Golay derivative weights (matches librosa.feature.delta)
  // Note: librosa convolves with reversed SavGol kernel, so order=1 has positive right weights
  const w1 = [-4 / 60, -3 / 60, -2 / 60, -1 / 60, 0, 1 / 60, 2 / 60, 3 / 60, 4 / 60];
  const w2 = [28 / 462, 7 / 462, -8 / 462, -17 / 462, -20 / 462, -17 / 462, -8 / 462, 7 / 462, 28 / 462];
  const weights = order === 1 ? w1 : w2;
  const half = 4;
  const out = new Float32Array(nRows * nFrames);

  for (let r = 0; r < nRows; r++) {
    const rowOff = r * nFrames;
    for (let t = 0; t < nFrames; t++) {
      let acc = 0;
      for (let k = -half; k <= half; k++) {
        const idx = Math.min(nFrames - 1, Math.max(0, t + k));
        acc += mat[rowOff + idx] * weights[k + half];
      }
      out[rowOff + t] = acc;
    }
  }
  return out;
}

export function extractV3MfccTensor(y) {
  // Pad short clips + reflect-pad N_FFT//2 for centered STFT frames (matches librosa center=True)
  const paddedSig = y.length < N_FFT ? (() => {
    const p = new Float32Array(N_FFT);
    p.set(y);
    return p;
  })() : y;

  // Pre-emphasis (coef 0.95)
  const yPe = new Float32Array(paddedSig.length);
  yPe[0] = paddedSig[0];
  for (let i = 1; i < paddedSig.length; i++) {
    yPe[i] = paddedSig[i] - 0.95 * paddedSig[i - 1];
  }

  const pad = N_FFT >> 1;
  const centered = new Float32Array(yPe.length + 2 * pad);
  centered.set(yPe, pad);
  const nFrames = Math.max(1, Math.floor((centered.length - N_FFT) / HOP_LENGTH) + 1);

  const mfcc = new Float32Array(N_MFCC * nFrames);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float32Array(N_BINS);
  const melLog = new Float32Array(N_MELS);
  const melAll = new Float32Array(N_MELS * nFrames);

  let maxDb = -1e9;
  for (let t = 0; t < nFrames; t++) {
    const offset = t * HOP_LENGTH;
    for (let n = 0; n < N_FFT; n++) {
      re[n] = centered[offset + n] * HANN_WIN[n];
      im[n] = 0.0;
    }
    fftRadix2(re, im);

    for (let k = 0; k < N_BINS; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    for (let m = 0; m < N_MELS; m++) {
      let s = 0.0;
      const mOff = m * N_BINS;
      for (let k = 0; k < N_BINS; k++) s += MEL_BASIS[mOff + k] * power[k];
      const db = 10.0 * Math.log10(Math.max(1e-10, s));
      melAll[m * nFrames + t] = db;
      if (db > maxDb) maxDb = db;
    }
  }

  const minDb = maxDb - 80.0;
  for (let t = 0; t < nFrames; t++) {
    for (let m = 0; m < N_MELS; m++) {
      melLog[m] = Math.max(minDb, melAll[m * nFrames + t]);
    }
    for (let k = 0; k < N_MFCC; k++) {
      let s = 0.0;
      const kOff = k * N_MELS;
      for (let m = 0; m < N_MELS; m++) s += DCT_MAT[kOff + m] * melLog[m];
      mfcc[k * nFrames + t] = s;
    }
  }

  const d1 = computeDelta(mfcc, N_MFCC, nFrames, 1);
  const d2 = computeDelta(mfcc, N_MFCC, nFrames, 2);

  // Hybrid v3 normalization:
  //   Channel 0 bin 0: mean-centered, scaled by 60.0
  //   Channel 0 bins 1..39 + Channel 1 + Channel 2: per-row CMVN
  const normChannel = (src, isChannel0) => {
    const out = new Float32Array(N_MFCC * nFrames);
    for (let r = 0; r < N_MFCC; r++) {
      const off = r * nFrames;
      let mu = 0;
      for (let t = 0; t < nFrames; t++) mu += src[off + t];
      mu /= nFrames;

      let sd = 60.0;
      if (!(isChannel0 && r === 0)) {
        let varSum = 0;
        for (let t = 0; t < nFrames; t++) {
          const diff = src[off + t] - mu;
          varSum += diff * diff;
        }
        sd = Math.sqrt(varSum / nFrames);
        if (sd < 1e-5) sd = 1.0;
      }
      for (let t = 0; t < nFrames; t++) {
        let v = (src[off + t] - mu) / sd;
        if (v > 4.0) v = 4.0;
        if (v < -4.0) v = -4.0;
        out[off + t] = v;
      }
    }
    return out;
  };

  const c0 = normChannel(mfcc, true);
  const c1 = normChannel(d1, false);
  const c2 = normChannel(d2, false);

  // Center-pad with 0.0 or center-crop to TARGET_FRAMES (108) -> flat (3, 40, 108)
  const out = new Float32Array(3 * N_MFCC * TARGET_FRAMES);
  const channels = [c0, c1, c2];
  const srcStart = nFrames > TARGET_FRAMES ? Math.floor((nFrames - TARGET_FRAMES) / 2) : 0;
  const dstStart = nFrames < TARGET_FRAMES ? Math.floor((TARGET_FRAMES - nFrames) / 2) : 0;
  const copyLen = Math.min(nFrames, TARGET_FRAMES);

  for (let c = 0; c < 3; c++) {
    const chSrc = channels[c];
    const chDstOff = c * N_MFCC * TARGET_FRAMES;
    for (let r = 0; r < N_MFCC; r++) {
      const sRow = r * nFrames + srcStart;
      const dRow = chDstOff + r * TARGET_FRAMES + dstStart;
      for (let t = 0; t < copyLen; t++) {
        out[dRow + t] = chSrc[sRow + t];
      }
    }
  }
  return out;
}
