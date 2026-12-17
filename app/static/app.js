"use strict";

// Fixed colour per emotion. Every coloured mark also carries its name.
const COLOURS = {
  neutral: "#8b95a3", happy: "#f2a600", sad: "#257de0", angry: "#ec4647",
  fearful: "#6a4ce2", disgust: "#008a17", surprised: "#ee7fac",
};
const MAX_SECONDS = 60;

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let recording = null;     // set while the microphone is open
let currentSamples = null;
let busy = false;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/* ---------- audio helpers ---------- */

// The server only needs 16 kHz mono, so we convert in the browser. This also
// means any format the browser can play (m4a, webm...) works without ffmpeg.
async function toWav16k(arrayBuffer) {
  const context = new AudioContext();
  let decoded;
  try {
    decoded = await context.decodeAudioData(arrayBuffer);
  } finally {
    context.close();
  }
  const rate = 16000;
  const offline = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * rate)), rate);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const samples = (await offline.startRendering()).getChannelData(0);
  return { samples, blob: encodeWav(samples, rate) };
}

function encodeWav(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);          // PCM
  view.setUint16(22, 1, true);          // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => {
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true);
  });
  return new Blob([view], { type: "audio/wav" });
}

/* ---------- drawing ---------- */

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  return [ctx, canvas.clientWidth, canvas.clientHeight];
}

function drawWave(samples) {
  const [ctx, width, height] = sizeCanvas($("wave"));
  const mid = height / 2;
  if (!samples || !samples.length) {
    ctx.fillStyle = css("--line");
    ctx.fillRect(0, mid, width, 1);
    return;
  }
  const bars = Math.floor(width / 3);
  const step = Math.max(1, Math.floor(samples.length / bars));
  const peaks = [];
  for (let i = 0; i < bars; i++) {
    let peak = 0;
    for (let j = i * step; j < Math.min(samples.length, (i + 1) * step); j++) {
      peak = Math.max(peak, Math.abs(samples[j]));
    }
    peaks.push(peak);
  }
  const top = Math.max(0.05, ...peaks);
  ctx.fillStyle = css("--accent");
  peaks.forEach((p, i) => {
    const h = Math.max(1, (p / top) * (height - 8));
    ctx.fillRect(i * 3, mid - h / 2, 2, h);
  });
}

function drawMfcc(matrix) {
  const canvas = $("mfcc");
  const rows = matrix.length;
  const cols = matrix[0].length;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(cols, rows);
  const stops = [[36, 86, 199], [240, 240, 239], [201, 42, 60]];   // blue, grey, red
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = (matrix[r][c] + 3) / 6 * 2;          // 0..2
      const i = Math.min(1, Math.floor(t));
      const f = t - i;
      const at = ((rows - 1 - r) * cols + c) * 4;
      for (let k = 0; k < 3; k++) {
        image.data[at + k] = stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f;
      }
      image.data[at + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

function barRows(body, entries, highlight) {
  body.replaceChildren(...entries.map(([name, value]) => {
    const row = document.createElement("tr");
    if (highlight) row.className = name === highlight ? "top" : "dim";
    const head = document.createElement("th");
    head.textContent = name;
    const track = document.createElement("td");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${(value * 100).toFixed(1)}%`;
    track.append(fill);
    const number = document.createElement("td");
    number.className = "value";
    number.textContent = `${Math.round(value * 100)}%`;
    row.title = `${name}: ${(value * 100).toFixed(1)}%`;
    row.append(head, track, number);
    return row;
  }));
}

/* ---------- results ---------- */

function showResult(result, source) {
  $("result").hidden = false;
  $("features").hidden = false;
  $("emotion").textContent = result.emotion;
  $("emotion").style.borderBottom = `8px solid ${COLOURS[result.emotion]}`;
  $("emotion").style.display = "inline-block";
  const percent = `${Math.round(result.confidence * 100)}%`;
  $("confidence").textContent = result.uncertain
    ? `Only ${percent} probability, so treat this as a guess.`
    : `${percent} probability`;
  barRows($("bars"), Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]), result.emotion);
  drawMfcc(result.mfcc);

  const strip = $("timeline");
  strip.hidden = result.timeline.length === 0;
  strip.replaceChildren(...result.timeline.map((w) => {
    const item = document.createElement("li");
    item.style.borderTopColor = COLOURS[w.emotion];
    item.textContent = w.emotion;
    const when = document.createElement("small");
    when.textContent = `${w.start.toFixed(1)}–${w.end.toFixed(1)} s`;
    item.append(when);
    item.title = `${Math.round(w.confidence * 100)}% probability`;
    return item;
  }));

  $("history-section").hidden = false;
  const row = document.createElement("tr");
  [source, result.emotion, percent].forEach((value) => {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.append(cell);
  });
  $("history").prepend(row);
}

async function analyse(arrayBuffer, source) {
  if (busy) return;
  busy = true;
  setStatus("Listening...");
  try {
    const { samples, blob } = await toWav16k(arrayBuffer);
    currentSamples = samples;
    drawWave(samples);
    const player = $("player");
    URL.revokeObjectURL(player.src);
    player.src = URL.createObjectURL(blob);
    player.hidden = false;

    const form = new FormData();
    form.append("file", blob, "clip.wav");
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || "The server could not analyse that.");
    showResult(body, source);
    setStatus("");
  } catch (error) {
    // hide the previous answer so it is not mistaken for this clip's
    $("result").hidden = true;
    $("features").hidden = true;
    $("timeline").hidden = true;
    const unreadable = error.name === "EncodingError";
    setStatus(unreadable ? "This browser cannot read that file. Try WAV or MP3." : error.message, true);
  } finally {
    busy = false;
  }
}

/* ---------- microphone ---------- */

async function startRecording() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, noiseSuppression: false, autoGainControl: false },
    });
  } catch {
    setStatus("No microphone access. Allow it in the browser, or open a file instead.", true);
    return;
  }
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  context.createMediaStreamSource(stream).connect(analyser);
  const recorder = new MediaRecorder(stream);
  const chunks = [];
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    context.close();
    analyse(await new Blob(chunks).arrayBuffer(), "Microphone");
  };
  recorder.start();

  const started = Date.now();
  const live = new Float32Array(analyser.fftSize);
  const meter = () => {
    if (!recording) return;
    analyser.getFloatTimeDomainData(live);
    drawWave(live);
    const seconds = (Date.now() - started) / 1000;
    setStatus(`Recording ${seconds.toFixed(0)} s. Say a sentence or two, then press Stop.`);
    if (seconds >= MAX_SECONDS) stopRecording();
    else requestAnimationFrame(meter);
  };
  recording = recorder;
  $("record").textContent = "Stop";
  meter();
}

function stopRecording() {
  recording.stop();
  recording = null;
  $("record").textContent = "Record";
}

/* ---------- setup ---------- */

async function loadInfo() {
  const info = await (await fetch("/api/info")).json();
  if (info.samples.length) {
    $("samples").hidden = false;
    info.samples.forEach((name) => {
      const button = document.createElement("button");
      button.type = "button";
      // file names look like "angry_ravdess.wav"
      const [emotion, corpus] = name.replace(".wav", "").split("_");
      button.textContent = `${emotion} (${corpus.toUpperCase()})`;
      button.onclick = async () => {
        const data = await (await fetch(`/samples/${name}`)).arrayBuffer();
        analyse(data, `Sample: ${button.textContent}`);
      };
      $("samples").append(button);
    });
  }
  const results = info.results;
  if (results) {
    const best = results.models[info.arch];
    $("reliability").hidden = false;
    $("reliability-text").textContent =
      `On people it had never heard, this model picked the right emotion ` +
      `${Math.round(best.accuracy * 100)}% of the time. Guessing would manage about 14%.`;
    barRows($("recall"), Object.entries(best.recall).sort((a, b) => b[1] - a[1]));
  }
}

$("record").onclick = () => (recording ? stopRecording() : startRecording());
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (file) analyse(await file.arrayBuffer(), file.name);
  e.target.value = "";
};
$("open-label").onkeydown = (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("file").click();
  }
};
window.addEventListener("resize", () => drawWave(currentSamples));
drawWave(null);
loadInfo();
