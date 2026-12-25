import React from "react";

export default function Header({ status, activeTab, onTabChange, savedCount }) {
  const modelReady = status?.adapter_ready;
  const modelLabel = !status
    ? "Checking model..."
    : modelReady
      ? status.model_loaded
        ? "Model ready"
        : "Model available"
      : "Adapter unavailable";

  const dbConnected = Boolean(status?.db_connected);
  const dbLabel = !status
    ? "Checking DB..."
    : dbConnected
      ? "MongoDB connected"
      : "MongoDB offline";

  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          சு
        </div>
        <div>
          <strong>SiddhaVerse AI</strong>
          <span>Tamil Siddha Verse Interpreter</span>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Primary">
        <button
          type="button"
          className={`nav-tab ${activeTab === "translate" ? "active" : ""}`}
          onClick={() => onTabChange("translate")}
        >
          Translator
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "history" ? "active" : ""}`}
          onClick={() => onTabChange("history")}
        >
          History
          {typeof savedCount === "number" && (
            <span className="tab-badge">{savedCount}</span>
          )}
        </button>
      </nav>

      <div className="status-group">
        <div
          className={`status ${
            !status ? "" : modelReady && !status.error ? "ready" : "error"
          }`}
          title={status?.error || status?.adapter_dir || ""}
        >
          <span className="status-dot" />
          <span>{modelLabel}</span>
        </div>
        <div
          className={`status ${
            !status ? "" : dbConnected ? "ready" : "warn"
          }`}
          title={status?.db_error || `${status?.db_name || ""}.${status?.db_collection || ""}`}
        >
          <span className="status-dot" />
          <span>{dbLabel}</span>
        </div>
      </div>
    </header>
  );
}
