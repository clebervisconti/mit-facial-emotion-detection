const COLOR = { happy: "--cat-3", sad: "--cat-2", neutral: "--cat-1", surprise: "--cat-4" };
const ORDER = ["happy", "sad", "neutral", "surprise"];
const COPY = {
  detect: ["Studio", "Read the face in the crop.", "A detector finds the face, the crop is reduced to 48×48, and the chosen network scores happy, sad, neutral, and surprise. A thin margin is handed back to a person."],
  dataset: ["Dataset", "Four expressions, one channel, 48 pixels.", "Train, validation, and test are folder splits. The pictures are grayscale crops. Surprise is the easy class. Sad and neutral are the collision."],
  models: ["Models", "Same data, same rules, seven networks.", "Custom networks on grayscale, one RGB twin, and three frozen ImageNet backbones. Validation accuracy picks the winner. Test accuracy is reported and not trusted to rank them."],
  architecture: ["Architecture", "Crop, then classify, then defer.", "The training images are already faces. The studio repeats that crop before the network sees anything, and the saved file contains its own preprocessing."],
  definitions: ["Definitions", "The words the model depends on.", "Short definitions for the operations, the metrics, and the product rules used in the notebook."],
  configuration: ["Configuration", "What was held constant.", "Architecture is the thing that changed. Optimizer, augmentation, class weights, and early stopping did not."],
  resources: ["Resources", "Papers, libraries, and the write-up.", "The backbones, the face detector, and the facial-expression challenge this dataset descends from."],
  brief: ["Brief", "What to ship, and what to refuse.", "Findings, the reason for the design, and the actions, costs, and risks for anyone who would put this in front of a customer."],
};
const NOTES = {
  happy: "The mouth lifts and the cheek follows. Teeth show often, and the outer eye creases. The separating cue is that lift. An open mouth alone is not enough, or surprise will be called happy.",
  sad: "The mouth pulls down or presses shut, the brow sits heavier, and the gaze often drops. In profile only one corner of the mouth remains. A slight version of this face is a resting face, which is the neutral label.",
  neutral: "Neutral means no prominent emotion. Closed relaxed mouth, quiet brow, open eyes. Sunglasses and blank stares land here because the class is a residual. Its cue is an absence, so it trades errors with sad.",
  surprise: "Wide eyes, raised brows, a rounded open mouth. Hands often cover the mouth, which hides the easiest cue and leaves the eyes. This is the class a person can pick out at a glance, and the one the model should recall most cleanly.",
};
const GLOSSARY = [
  ["Convolution", "A small filter slides across the face and is reused at every position. A mouth-corner detector does not need a separate weight for every pixel."],
  ["Feature map", "The image produced by one filter. Bright locations are where that filter matched."],
  ["Max pooling", "Keeps the strongest response in a small window and throws the rest away. It gives a little tolerance when the face is not perfectly centered."],
  ["ReLU and Leaky ReLU", "ReLU zeroes negative activations. Leaky ReLU lets a small negative slope through so a unit is less likely to die during training."],
  ["Batch normalization", "Recenters each mini-batch. It steadies training. Convolutional layers that feed it do not need their own bias."],
  ["Dropout", "Randomly ignores units during training so the network cannot depend on one co-adapted path. It is off when the model scores a customer."],
  ["Global average pooling", "Averages each feature map down to one number. Used in the five-block network so a 512-channel map does not explode into a giant dense layer."],
  ["Softmax", "Turns the four raw scores into positive numbers that add up to one. The largest is the predicted emotion. The gap to the second is the margin."],
  ["Sparse categorical cross-entropy", "The training loss for an integer class label. It pushes probability onto the correct emotion and away from the other three."],
  ["Class weight", "Surprise is a little rarer in training, so its mistakes count a little more. The weights are mild because the imbalance is mild."],
  ["Early stopping", "Training halts when validation accuracy has not improved for six epochs, and the weights from the best epoch are restored."],
  ["Transfer learning", "A network trained on ImageNet is frozen and a new four-class head is trained on top. Here the prior is a weak match for a 48×48 gray face."],
  ["Macro F1", "The unweighted average of per-class F1. It stops a happy-heavy validation set from hiding a model that never finds sadness."],
  ["Confusion matrix", "Rows are the true emotion, columns are the prediction. The off-diagonal is the product risk."],
  ["Affective computing", "Systems that estimate emotion and respond. Estimation is not understanding, and a single frame is not a mental state."],
  ["Margin", "The difference between the top score and the runner-up. Below 0.12, or a top score below 0.45, the studio asks a person to decide."],
];

const state = {
  overview: null,
  streaming: false,
  stream: null,
  busy: false,
  timer: null,
  cm: "validation",
};

const $ = (id) => document.getElementById(id);

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
function tone(label) {
  return cssVar(COLOR[label] || "--text-on-media");
}
function currentTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}
function applyTheme(theme, persist) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  if (persist) localStorage.setItem("cs-theme", next);
  const button = $("theme-toggle");
  if (button) button.textContent = next === "dark" ? "Light theme" : "Dark theme";
}
function setBanner(kind, title, text) {
  const banner = $("banner");
  const icon = kind === "success"
    ? '<svg class="cs-icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><path d="m16 9-5.5 5.5L8 12"></path></svg>'
    : kind === "warning"
      ? '<svg class="cs-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"></path><path d="M12 9v4"></path><path d="M12 17h.01"></path></svg>'
      : '<svg class="cs-icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><path d="m15 9-6 6"></path><path d="m9 9 6 6"></path></svg>';
  banner.className = "banner";
  banner.innerHTML = `<div class="cs-alert cs-alert-${kind}">${icon}<div class="cs-alert-body"><p class="cs-alert-title">${esc(title)}</p><p class="cs-alert-text">${esc(text)}</p></div></div>`;
}

function esc(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}
function inline(value) {
  return esc(value).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}
function pct(value) {
  return `${(100 * value).toFixed(1)}%`;
}

function renderProse(markdown) {
  if (!markdown) return "";
  return markdown.trim().split(/\n\n+/).map((block) => {
    if (block.startsWith("| ")) return renderTable(block);
    if (block.startsWith("### ")) return `<h3>${inline(block.slice(4))}</h3>`;
    if (block.startsWith("## ")) return `<h2>${inline(block.slice(3))}</h2>`;
    const lines = block.split("\n");
    if (lines.every((line) => line.startsWith("- "))) {
      return `<ul>${lines.map((line) => `<li>${inline(line.slice(2))}</li>`).join("")}</ul>`;
    }
    return `<p>${inline(lines.join(" "))}</p>`;
  }).join("");
}

function renderTable(block) {
  const rows = block.trim().split("\n").filter((line) => !line.includes("---"));
  const cells = rows.map((line) => line.split("|").slice(1, -1).map((cell) => cell.trim()));
  const head = cells[0].map((cell) => `<th>${inline(cell)}</th>`).join("");
  const body = cells.slice(1).map((row) => `<tr>${row.map((cell) => `<td>${inline(cell)}</td>`).join("")}</tr>`).join("");
  return `<div class="cs-table-wrap"><table class="cs-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function show(id) {
  const copy = COPY[id] || COPY.detect;
  $("eyebrow").textContent = copy[0];
  $("title").textContent = copy[1];
  $("lede").textContent = copy[2];
  document.querySelectorAll(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === `panel-${id}`));
  document.querySelectorAll(".rail button[data-go]").forEach((button) => {
    const on = button.dataset.go === id;
    button.classList.toggle("active", on);
    if (on) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  if (location.hash !== `#${id}`) history.replaceState(null, "", `#${id}`);
}

async function boot() {
  applyTheme(currentTheme(), false);
  $("theme-toggle").addEventListener("click", () => {
    applyTheme(currentTheme() === "dark" ? "light" : "dark", true);
    if (state.overview) {
      renderDataset();
      renderModels();
    }
  });
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", (event) => {
    if (localStorage.getItem("cs-theme")) return;
    applyTheme(event.matches ? "light" : "dark", false);
    if (state.overview) {
      renderDataset();
      renderModels();
    }
  });
  document.querySelectorAll(".rail button[data-go]").forEach((button) => {
    button.addEventListener("click", () => show(button.dataset.go));
  });
  window.addEventListener("hashchange", () => show(location.hash.slice(1) || "detect"));
  $("glossary").innerHTML = GLOSSARY.map(([term, text]) => `<div><dt>${esc(term)}</dt><dd>${esc(text)}</dd></div>`).join("");
  $("class-notes").innerHTML = ORDER.map((label) => `
    <article class="class-card">
      <h3>${label}</h3>
      <p>${esc(NOTES[label])}</p>
      <div class="thumbs" data-label="${label}"></div>
    </article>`).join("");
  show(location.hash.slice(1) || "detect");
  try {
    state.overview = await fetch("/api/overview").then((response) => response.json());
  } catch (error) {
    state.overview = { models: [], counts: null };
  }
  renderDataset();
  renderModels();
  renderArchitecture();
  renderConfig();
  renderBrief();
  await renderTestThumbs();
  $("camera-btn").addEventListener("click", toggleCamera);
  $("upload").addEventListener("change", onUpload);
  $("model-select").addEventListener("change", () => { if ($("still").src) scoreCurrentStill(); });
  $("curve-select").addEventListener("change", renderCurve);
  $("cm-val").addEventListener("click", () => { state.cm = "validation"; renderConfusion(); });
  $("cm-test").addEventListener("click", () => { state.cm = "test"; renderConfusion(); });
  show(location.hash.slice(1) || "detect");
}

function renderDataset() {
  const counts = state.overview.counts;
  if (!counts) return;
  const totals = Object.fromEntries(Object.entries(counts).map(([split, labels]) => [split, Object.values(labels).reduce((a, b) => a + b, 0)]));
  $("split-stats").innerHTML = ["train", "validation", "test"].map((split) => `
    <div class="stat cs-kpi"><b class="stat-m">${totals[split].toLocaleString()}</b><span class="label">${split}</span></div>`).join("") +
    `<div class="stat cs-kpi"><b class="stat-m">${Object.values(totals).reduce((a, b) => a + b, 0).toLocaleString()}</b><span class="label">all faces</span></div>`;
  $("share-chart").innerHTML = ORDER.map((label) => {
    const bits = [["train", "tr"], ["validation", "val"], ["test", "te"]].map(([split, short]) => {
      const share = totals[split] ? counts[split][label] / totals[split] : 0;
      return `${short} ${(100 * share).toFixed(0)}%`;
    }).join(" · ");
    const trainShare = totals.train ? counts.train[label] / totals.train : 0;
    return `<div class="bar-row"><span style="text-transform:capitalize">${label}</span><div class="track"><div class="fill" style="width:${trainShare * 100}%;background:var(${COLOR[label]})"></div></div><span>${bits}</span></div>`;
  }).join("");
  ORDER.forEach(async (label) => {
    const files = await fetch(`/api/samples?split=train&label=${label}&n=6`).then((response) => response.json());
    const host = document.querySelector(`.thumbs[data-label="${label}"]`);
    host.innerHTML = files.map((file) => `<img src="${esc(file.url)}" alt="${label} training face">`).join("");
  });
}

async function renderTestThumbs() {
  const host = $("test-thumbs");
  const batches = await Promise.all(ORDER.map((label) => fetch(`/api/samples?split=test&label=${label}&n=1`).then((response) => response.json())));
  host.innerHTML = "";
  ORDER.forEach((label, index) => {
    const file = batches[index][0];
    if (!file) return;
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = `<img src="${esc(file.url)}" alt="Test ${label}">`;
    button.addEventListener("click", () => scoreUrl(file.url));
    host.appendChild(button);
  });
}

function models() {
  return (state.overview && state.overview.models) || [];
}

function renderModels() {
  const rows = models();
  if (!rows.length) return;
  $("models-pending").hidden = true;
  $("models-body").hidden = false;
  const best = Math.max(...rows.map((model) => model.val_accuracy));
  const floor = Math.min(0.45, ...rows.map((model) => model.val_accuracy)) - 0.02;
  $("model-bars").innerHTML = rows.map((model) => {
    const width = ((model.val_accuracy - floor) / (1 - floor)) * 100;
    return `<div class="bar-row"><span>${esc(model.name)}</span><div class="track"><div class="fill" style="width:${width}%;background:${model.key === state.overview.final_model_key ? "var(--data-1)" : "var(--data-2)"}"></div></div><span>${pct(model.val_accuracy)}</span></div>`;
  }).join("") + `<p class="muted">Validation accuracy. The scale starts at ${pct(Math.max(floor, 0))} so a one-point gap stays visible. Best raw value ${pct(best)}.</p>`;
  const head = `<tr><th>Model</th><th>Input</th><th>Trainable</th><th>Val</th><th>Test</th><th>Macro F1</th><th>Epoch kept</th></tr>`;
  const body = rows.map((model) => `
    <tr class="${model.key === state.overview.final_model_key ? "chosen" : ""}">
      <td>${esc(model.name)}</td><td>${esc(model.color_mode)}</td>
      <td>${model.trainable_params.toLocaleString()}</td>
      <td>${pct(model.val_accuracy)}</td><td>${pct(model.test_accuracy)}</td>
      <td>${pct(model.macro_f1)}</td><td>${model.best_epoch} / ${model.epochs_ran}</td>
    </tr>`).join("");
  $("model-table").innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  const options = rows.map((model) => `<option value="${esc(model.key)}">${esc(model.name)}</option>`).join("");
  $("curve-select").innerHTML = options;
  $("model-select").innerHTML = rows.filter((model) => model.available).map((model) => {
    const selected = model.key === state.overview.final_model_key ? "selected" : "";
    return `<option value="${esc(model.key)}" ${selected}>${esc(model.name)}</option>`;
  }).join("");
  if (state.overview.final_model_key) $("curve-select").value = state.overview.final_model_key;
  renderCurve();
  renderConfusion();
}

function renderCurve() {
  const model = models().find((item) => item.key === $("curve-select").value) || models()[0];
  if (!model) return;
  const train = model.history.accuracy;
  const val = model.history.val_accuracy;
  const w = 640, h = 220, pad = 28;
  const all = train.concat(val);
  const min = Math.min(0.2, ...all);
  const max = Math.max(...all, 0.5);
  const x = (i, n) => pad + (i / Math.max(n - 1, 1)) * (w - pad * 2);
  const y = (v) => h - pad - ((v - min) / (max - min)) * (h - pad * 2);
  const path = (series) => series.map((value, index) => `${index ? "L" : "M"}${x(index, series.length).toFixed(1)},${y(value).toFixed(1)}`).join(" ");
  const best = model.best_epoch - 1;
  $("curve").innerHTML = `
    <svg class="curve" viewBox="0 0 ${w} ${h}" role="img" aria-label="Accuracy curves for ${esc(model.name)}">
      <path d="${path(train)}" fill="none" stroke="var(--data-2)" stroke-width="1.5" stroke-dasharray="6 3"/>
      <path d="${path(val)}" fill="none" stroke="var(--data-1)" stroke-width="2"/>
      <circle cx="${x(best, val.length)}" cy="${y(val[best])}" r="4" fill="var(--data-1)"/>
      <text x="${pad}" y="18" fill="var(--data-2)" font-size="12">Train</text>
      <text x="${pad + 52}" y="18" fill="var(--data-1)" font-size="12">Validation</text>
    </svg>`;
}

function renderConfusion() {
  const key = state.cm === "test" ? "confusion_matrix_test" : "confusion_matrix_validation";
  const matrix = state.overview[key];
  if (!matrix) return;
  const names = state.overview.class_names;
  const max = Math.max(...matrix.flat());
  const header = `<div></div>${names.map((name) => `<div>${esc(name)}</div>`).join("")}`;
  const rows = matrix.map((row, i) => `<div>${esc(names[i])}</div>` + row.map((value) => {
    const shade = max ? value / max : 0;
    const color = shade > 0.55 ? "var(--text-inverse)" : "var(--text)";
    const bg = `color-mix(in srgb, var(--data-1) ${Math.round((0.08 + shade * 0.85) * 100)}%, transparent)`;
    return `<div style="background:${bg};color:${color}">${value}</div>`;
  }).join("")).join("");
  $("confusion").innerHTML = `<div class="heat" style="grid-template-columns: 90px repeat(${names.length}, 1fr)">${header}${rows}</div>`;
  $("cm-note").textContent = state.cm === "test"
    ? "Test matrix, 32 images per class. Useful as a check, too small to rank which emotions collide."
    : "Validation matrix, 4,977 images. This is the matrix to read when deciding where the product must defer.";
  $("cm-val").classList.toggle("cs-btn-primary", state.cm === "validation");
  $("cm-test").classList.toggle("cs-btn-primary", state.cm === "test");
}

function renderArchitecture() {
  const layers = state.overview.final_layers || [];
  if (!layers.length) {
    $("layers").innerHTML = `<p class="muted">Layer shapes appear with the trained model.</p>`;
    return;
  }
  const chosen = models().find((model) => model.key === state.overview.final_model_key);
  if (chosen) {
    $("arch-blurb").textContent = `${chosen.name} is the selected file. ${chosen.summary}`;
  }
  $("layers").innerHTML = `<div class="cs-table-wrap"><table class="cs-table"><thead><tr><th>Layer</th><th>Type</th><th>Output</th><th>Parameters</th></tr></thead><tbody>${
    layers.map((layer) => `<tr><td>${esc(layer.name)}</td><td>${esc(layer.type)}</td><td>${esc((layer.output || []).join(" × "))}</td><td class="cs-num">${(layer.params || 0).toLocaleString()}</td></tr>`).join("")
  }</tbody></table></div>`;
}

function renderConfig() {
  const config = state.overview.config;
  if (!config) {
    $("config").innerHTML = `<p class="muted">Run the solution notebook to record the configuration.</p>`;
    return;
  }
  const rows = [
    ["Image", `${config.image_size}×${config.image_size}`],
    ["Batch size", config.batch_size],
    ["Seed", config.seed],
    ["Optimizer", `${config.optimizer}, learning rate ${config.learning_rate}`],
    ["Loss", config.loss],
    ["Early stopping", config.early_stopping],
    ["Learning-rate schedule", config.reduce_lr],
    ["Epoch budgets", `base ${config.epoch_budget.base}, second ${config.epoch_budget.second}, transfer ${config.epoch_budget.transfer}, complex ${config.epoch_budget.complex}`],
    ["Augmentation", config.augmentation.join("; ")],
    ["Class weights", Object.entries(config.class_weight).map(([name, weight]) => `${name} ${weight.toFixed(3)}`).join(", ")],
    ["Selection", config.selection_rule],
  ];
  $("config").innerHTML = `<div class="cs-table-wrap"><table class="cs-table"><tbody>${rows.map(([key, value]) => `<tr><th>${esc(key)}</th><td>${esc(value)}</td></tr>`).join("")}</tbody></table></div>`;
}

function renderBrief() {
  const narrative = state.overview.narrative;
  if (!narrative || !narrative.conclusion) return;
  $("brief").innerHTML = renderProse(narrative.conclusion);
}

function selectedModel() {
  return $("model-select").value || (state.overview && state.overview.final_model_key) || "";
}

async function scoreBlob(blob) {
  const data = new FormData();
  data.append("file", blob, "frame.jpg");
  data.append("model_key", selectedModel());
  const response = await fetch("/api/predict", { method: "POST", body: data });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "Prediction failed");
  return payload;
}

function drawFaces(payload) {
  const canvas = $("overlay");
  const video = $("video");
  const still = $("still");
  const source = still.hidden ? video : still;
  const width = payload.width;
  const height = payload.height;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  payload.faces.forEach((face) => {
    const [x, y, w, h] = face.box;
    ctx.strokeStyle = tone(face.emotion);
    ctx.lineWidth = Math.max(2, width / 240);
    ctx.strokeRect(x, y, w, h);
    ctx.font = `${Math.max(14, width / 38)}px Geist, sans-serif`;
    const label = `${face.emotion} ${(100 * face.confidence).toFixed(0)}%`;
    const ty = Math.max(18, y - 6);
    ctx.fillStyle = tone(face.emotion);
    const tw = ctx.measureText(label).width + 10;
    ctx.fillRect(x, ty - 16, tw, 20);
    ctx.fillStyle = cssVar("--text-on-media");
    ctx.fillText(label, x + 5, ty);
  });
  source.width = source.width;
}

function showReadout(payload) {
  const face = payload.faces[0];
  const detection = payload.detection || (payload.fallback ? "full_frame" : "detected");
  $("readout-kicker").textContent = detection === "crop"
    ? `Face crop · ${payload.model_name}`
    : detection === "full_frame"
      ? "No face detected"
      : `${payload.faces.length} face${payload.faces.length > 1 ? "s" : ""} · ${payload.model_name}`;
  $("emotion").textContent = face.emotion;
  $("emotion").style.color = `var(${COLOR[face.emotion]})`;
  $("confidence").textContent = `${pct(face.confidence)} · margin ${pct(face.margin)} over ${face.second}`;
  $("bars").innerHTML = ORDER.map((label) => {
    const value = face.probabilities[label] || 0;
    return `<div class="bar-row"><span style="text-transform:capitalize">${label}</span><div class="track"><div class="fill" style="width:${value * 100}%;background:var(${COLOR[label]})"></div></div><span>${pct(value)}</span></div>`;
  }).join("");
  if (detection === "full_frame") {
    setBanner("warning", "Unreliable frame", "No face was found, so the whole frame was scored. That is unreliable. Use a tighter photo, or one of the test-folder faces, which are already crops.");
  } else if (face.review) {
    setBanner("warning", "Needs a person", face.review_reason);
  } else {
    setBanner("success", "Wide margin", "The margin is wide enough for an assistant to change tone. It is still not a fact about the person.");
  }
  $("meta").textContent = `${payload.elapsed_ms} ms · ${payload.color_mode} · ${payload.width}×${payload.height}`;
  drawFaces(payload);
}

async function scoreUrl(url) {
  stopCamera();
  try {
    const blob = await fetch(url).then((response) => response.blob());
    const still = $("still");
    still.hidden = false;
    $("video").hidden = true;
    still.src = URL.createObjectURL(blob);
    await still.decode();
    showReadout(await scoreBlob(blob));
  } catch (error) {
    setBanner("critical", "Could not score", error.message);
  }
}

async function scoreCurrentStill() {
  if ($("still").hidden || !$("still").src) return;
  const blob = await fetch($("still").src).then((response) => response.blob());
  showReadout(await scoreBlob(blob));
}

async function onUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  stopCamera();
  const still = $("still");
  still.hidden = false;
  $("video").hidden = true;
  still.src = URL.createObjectURL(file);
  await still.decode();
  try {
    showReadout(await scoreBlob(file));
  } catch (error) {
    setBanner("critical", "Could not score", error.message);
  }
}

async function tick() {
  if (!state.streaming) return;
  if (!state.busy && $("video").videoWidth) {
    state.busy = true;
    try {
      const video = $("video");
      const grab = document.createElement("canvas");
      grab.width = video.videoWidth;
      grab.height = video.videoHeight;
      grab.getContext("2d").drawImage(video, 0, 0);
      const blob = await new Promise((resolve) => grab.toBlob(resolve, "image/jpeg", 0.85));
      showReadout(await scoreBlob(blob));
    } catch (error) {
      setBanner("critical", "Could not score", error.message);
    } finally {
      state.busy = false;
    }
  }
  state.timer = setTimeout(tick, 350);
}

async function toggleCamera() {
  if (state.streaming) {
    stopCamera();
    return;
  }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 } }, audio: false });
  } catch (error) {
    setBanner("warning", "Camera unavailable", "The camera is unavailable. Upload a photo or use a test-folder face.");
    return;
  }
  const video = $("video");
  video.hidden = false;
  $("still").hidden = true;
  video.srcObject = state.stream;
  await video.play();
  state.streaming = true;
  $("live").classList.add("on");
  $("camera-btn").textContent = "Stop camera";
  tick();
}

function stopCamera() {
  state.streaming = false;
  clearTimeout(state.timer);
  if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
  state.stream = null;
  $("live").classList.remove("on");
  $("camera-btn").textContent = "Start camera";
}

boot();
