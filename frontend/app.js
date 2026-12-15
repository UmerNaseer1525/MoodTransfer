const state = {
  contentFile: null,
  referenceFile: null,
  selectedPreset: null,
  strength: 100,
  busy: false,
};

const elements = {
  workspace: document.querySelector("#workspace"),
  closeButton: document.querySelector("#close-button"),
  saveButton: document.querySelector("#save-button"),
  contentInput: document.querySelector("#content-input"),
  referenceInput: document.querySelector("#reference-input"),
  strengthSlider: document.querySelector("#strength-slider"),
  strengthOutput: document.querySelector("#strength-output"),
  strengthLabel: document.querySelector("#strength-label"),
  presetList: document.querySelector("#preset-list"),
  outputImage: document.querySelector("#output-image"),
  outputStage: document.querySelector("#output-stage"),
  outputPlaceholder: document.querySelector("#output-placeholder"),
  processingOverlay: document.querySelector("#processing-overlay"),
  outputCaption: document.querySelector("#output-caption"),
  comparisonCard: document.querySelector("#comparison-card"),
  toast: document.querySelector("#toast"),
};

const view = new URLSearchParams(window.location.search).get("view") || "demo";
let toastTimer;
let transferTimer;

function showToast(message) {
  window.clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.hidden = false;
  toastTimer = window.setTimeout(() => {
    elements.toast.hidden = true;
  }, 4200);
}

function setBusy(isBusy) {
  state.busy = isBusy;
  elements.processingOverlay.hidden = !isBusy;
  elements.saveButton.disabled = isBusy || !elements.outputImage.src;
}

function setPreview(kind, fileOrUrl, label) {
  const preview = document.querySelector(`[data-preview="${kind}"]`);
  const placeholder = document.querySelector(`[data-placeholder="${kind}"]`);
  const name = document.querySelector(`[data-name="${kind}"]`);
  const dropzone = document.querySelector(`[data-dropzone="${kind}"]`);
  const url = typeof fileOrUrl === "string" ? fileOrUrl : URL.createObjectURL(fileOrUrl);

  preview.src = url;
  preview.hidden = false;
  placeholder.hidden = true;
  name.textContent = label;
  dropzone.classList.add("has-image");
}

function clearPresetSelection() {
  state.selectedPreset = null;
  document.querySelectorAll(".preset-button").forEach((button) => {
    button.classList.remove("is-active");
    button.setAttribute("aria-pressed", "false");
  });
}

function updateStrength() {
  state.strength = Number(elements.strengthSlider.value);
  const label = `${state.strength}%`;
  elements.strengthOutput.value = label;
  elements.strengthOutput.textContent = label;
  elements.strengthLabel.textContent = label;
  elements.strengthSlider.style.setProperty("--slider-progress", label);
}

function buildPresets(presets) {
  elements.presetList.replaceChildren();
  presets.forEach((preset, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "preset-button";
    button.textContent = preset.name;
    button.dataset.preset = String(index);
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => selectPreset(index));
    elements.presetList.append(button);
  });
}

async function requestTransfer(formData) {
  const response = await fetch("/api/process", {
    method: "POST",
    body: formData,
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "The transfer could not be completed.");
  }
  return payload;
}

async function requestPresetTransfer(index) {
  const response = await fetch("/api/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      preset: index,
      strength: state.strength,
      includeBaseline: view === "compare",
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "The transfer could not be completed.");
  }
  return payload;
}

function applyResult(payload, caption) {
  elements.outputImage.src = payload.result;
  elements.outputImage.hidden = false;
  elements.outputStage.classList.add("is-filled");
  elements.outputPlaceholder.hidden = true;
  elements.outputCaption.textContent = caption;
  elements.saveButton.disabled = false;

  if (view === "compare") {
    document.querySelector("#compare-content").src = payload.content;
    document.querySelector("#compare-reference").src = payload.reference;
    document.querySelector("#compare-baseline").src = payload.baseline;
    document.querySelector("#compare-result").src = payload.result;
  }
}

async function runTransfer() {
  if (state.busy) {
    return;
  }
  if (state.selectedPreset === null && (!state.contentFile || !state.referenceFile)) {
    showToast("Choose a content photo and a reference photo first.");
    return;
  }

  setBusy(true);
  try {
    let payload;
    if (state.selectedPreset !== null) {
      payload = await requestPresetTransfer(state.selectedPreset);
      const presetName = document.querySelector(
        `.preset-button[data-preset="${state.selectedPreset}"]`
      ).textContent;
      setPreview("content", payload.content, presetName);
      setPreview("reference", payload.reference, presetName);
    } else {
      const formData = new FormData();
      formData.append("content", state.contentFile);
      formData.append("reference", state.referenceFile);
      formData.append("strength", String(state.strength));
      payload = await requestTransfer(formData);
    }
    applyResult(payload, `Transfer complete at ${state.strength}% strength.`);
  } catch (error) {
    showToast(error.message);
  } finally {
    setBusy(false);
  }
}

function selectPreset(index) {
  state.selectedPreset = index;
  document.querySelectorAll(".preset-button").forEach((button) => {
    const active = Number(button.dataset.preset) === index;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  runTransfer();
}

function handleFile(kind, file) {
  if (!file) {
    return;
  }
  if (!["image/png", "image/jpeg", "image/bmp"].includes(file.type)) {
    showToast("Choose a PNG, JPG, or BMP image.");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showToast("The selected image exceeds 20 MB.");
    return;
  }

  state[`${kind}File`] = file;
  clearPresetSelection();
  setPreview(kind, file, file.name);
  if (state.contentFile && state.referenceFile) {
    runTransfer();
  }
}

function bindDropzone(kind) {
  const dropzone = document.querySelector(`[data-dropzone="${kind}"]`);
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    handleFile(kind, event.dataTransfer.files[0]);
  });
}

function saveOutput() {
  if (!elements.outputImage.src || elements.outputImage.hidden) {
    return;
  }
  const link = document.createElement("a");
  link.href = elements.outputImage.src;
  link.download = "mood-transfer.png";
  link.click();
}

async function closeApplication() {
  try {
    await fetch("/api/shutdown", { method: "POST" });
  } catch {
    // The server may already be shutting down.
  }
  window.close();
}

async function initialize() {
  document.body.classList.toggle("is-compare", view === "compare");
  elements.comparisonCard.hidden = view !== "compare";

  const response = await fetch("/api/presets");
  const payload = await response.json();
  buildPresets(payload.presets);

  elements.contentInput.addEventListener("change", (event) => {
    handleFile("content", event.target.files[0]);
  });
  elements.referenceInput.addEventListener("change", (event) => {
    handleFile("reference", event.target.files[0]);
  });
  document.querySelectorAll("[data-picker]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelector(`#${button.dataset.picker}-input`).click();
    });
  });
  bindDropzone("content");
  bindDropzone("reference");

  elements.strengthSlider.addEventListener("input", () => {
    updateStrength();
    window.clearTimeout(transferTimer);
    transferTimer = window.setTimeout(runTransfer, 180);
  });
  elements.saveButton.addEventListener("click", saveOutput);
  elements.closeButton.addEventListener("click", closeApplication);
  updateStrength();

  if (view === "compare") {
    selectPreset(0);
  } else {
    selectPreset(0);
  }
}

initialize().catch((error) => {
  showToast(error.message);
});
