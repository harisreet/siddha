const verseInput = document.getElementById("verseInput");
const characterCount = document.getElementById("characterCount");
const translateButton = document.getElementById("translateButton");
const clearButton = document.getElementById("clearButton");
const copyButton = document.getElementById("copyButton");
const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const results = document.getElementById("results");
const tamilResult = document.getElementById("tamilResult");
const englishResult = document.getElementById("englishResult");

function setBusy(busy) {
  translateButton.disabled = busy;
  translateButton.querySelector("span").textContent = busy ? "Translating..." : "Translate verse";
  loadingState.hidden = !busy;
  if (busy) {
    emptyState.hidden = true;
    results.hidden = true;
  }
}

async function checkStatus() {
  const status = document.getElementById("status");
  const statusText = document.getElementById("statusText");
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    status.classList.toggle("ready", data.adapter_ready);
    status.classList.toggle("error", !data.adapter_ready || Boolean(data.error));
    statusText.textContent = data.adapter_ready
      ? (data.model_loaded ? "Model ready" : "Model available")
      : "Adapter unavailable";
  } catch {
    status.classList.add("error");
    statusText.textContent = "Server unavailable";
  }
}

async function translate() {
  const verse = verseInput.value.trim();
  if (!verse) {
    verseInput.focus();
    return;
  }

  setBusy(true);
  try {
    const response = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verse })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Translation failed.");

    tamilResult.textContent = data.tamil || "No Tamil meaning was generated.";
    englishResult.textContent = data.english || "No English meaning was generated.";
    results.hidden = false;
    emptyState.hidden = true;
    copyButton.disabled = false;
  } catch (error) {
    results.hidden = true;
    emptyState.hidden = false;
    emptyState.querySelector("p").textContent = error.message;
  } finally {
    setBusy(false);
  }
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const temporary = document.createElement("textarea");
    temporary.value = text;
    document.body.appendChild(temporary);
    temporary.select();
    document.execCommand("copy");
    temporary.remove();
  }
}

verseInput.addEventListener("input", () => {
  characterCount.textContent = `${verseInput.value.length} / 5000`;
});
translateButton.addEventListener("click", translate);
clearButton.addEventListener("click", () => {
  verseInput.value = "";
  characterCount.textContent = "0 / 5000";
  verseInput.focus();
  tamilResult.textContent = "";
  englishResult.textContent = "";
  results.hidden = true;
  copyButton.disabled = true;
  emptyState.hidden = false;
  emptyState.querySelector("p").textContent = "Your Tamil and English meanings will appear here.";
});
copyButton.addEventListener("click", () => {
  copyText(`Tamil meaning:\n${tamilResult.textContent}\n\nEnglish meaning:\n${englishResult.textContent}`);
});
document.querySelectorAll(".section-copy").forEach((button) => {
  button.addEventListener("click", () => {
    copyText(document.getElementById(button.dataset.target).textContent);
  });
});
document.querySelectorAll(".example").forEach((button) => {
  button.addEventListener("click", () => {
    verseInput.value = button.dataset.verse;
    characterCount.textContent = `${verseInput.value.length} / 5000`;
    verseInput.focus();
  });
});

checkStatus();
