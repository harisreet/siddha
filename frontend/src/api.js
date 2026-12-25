const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message =
      (typeof data.detail === "string" && data.detail) ||
      data.error ||
      `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data;
}

export function fetchStatus() {
  return request("/api/status");
}

export function fetchExamples(limit = 6) {
  return request(`/api/examples?limit=${limit}`);
}

export function translateVerse(verse) {
  return request("/api/translate", {
    method: "POST",
    body: JSON.stringify({ verse }),
  });
}

export function fetchTranslations({ limit = 20, skip = 0, search = "" } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    skip: String(skip),
  });
  if (search.trim()) {
    params.set("search", search.trim());
  }
  return request(`/api/translations?${params.toString()}`);
}

export function deleteTranslation(id) {
  return request(`/api/translations/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export async function copyToClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const temp = document.createElement("textarea");
    temp.value = text;
    document.body.appendChild(temp);
    temp.select();
    const ok = document.execCommand("copy");
    temp.remove();
    return ok;
  }
}
