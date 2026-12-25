import React, { useState } from "react";
import { copyToClipboard } from "../api.js";

const MAX_LENGTH = 5000;

export default function TranslatorWorkspace({
  verse,
  onVerseChange,
  result,
  loading,
  error,
  examples,
  onTranslate,
  onClear,
}) {
  const [copiedKey, setCopiedKey] = useState(null);

  async function handleCopy(key, text) {
    if (!text) return;
    await copyToClipboard(text);
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((current) => (current === key ? null : current));
    }, 1500);
  }

  return (
    <>
      <section className="workspace">
        <div className="input-card">
          <div className="card-heading">
            <div>
              <span className="step">01</span>
              <h2>Source verse</h2>
            </div>
            <button type="button" className="clear-button" onClick={onClear}>
              Clear
            </button>
          </div>

          <label htmlFor="verseInput" className="sr-only">
            Classical Tamil verse
          </label>
          <textarea
            id="verseInput"
            maxLength={MAX_LENGTH}
            value={verse}
            onChange={(event) => onVerseChange(event.target.value)}
            placeholder="Paste the classical Tamil verse here..."
          />

          <div className="input-footer">
            <span>
              {verse.length} / {MAX_LENGTH}
            </span>
            <button
              type="button"
              className="translate-button"
              disabled={loading}
              onClick={onTranslate}
            >
              <span>{loading ? "Translating..." : "Translate verse"}</span>
              <span aria-hidden="true">→</span>
            </button>
          </div>
        </div>

        <div className="output-card">
          <div className="card-heading">
            <div>
              <span className="step">02</span>
              <h2>Interpretation</h2>
            </div>
            <button
              type="button"
              className="copy-button"
              disabled={!result}
              onClick={() =>
                handleCopy(
                  "all",
                  `Tamil meaning:\n${result.tamil}\n\nEnglish meaning:\n${result.english}`
                )
              }
            >
              {copiedKey === "all" ? "Copied" : "Copy"}
            </button>
          </div>

          {loading ? (
            <div className="loading-state">
              <div className="loader" />
              <p>Interpreting the verse...</p>
            </div>
          ) : result ? (
            <div className="results">
              <div className="meta-row">
                <span
                  className={`save-pill ${
                    result.saved_to_db ? "saved" : "unsaved"
                  }`}
                  title={result.db_error || ""}
                >
                  {result.saved_to_db
                    ? "Saved to MongoDB"
                    : "Not saved (MongoDB offline)"}
                </span>
                {typeof result.latency_ms === "number" && (
                  <span className="meta-text">
                    {(result.latency_ms / 1000).toFixed(2)}s
                  </span>
                )}
              </div>

              <article>
                <h3>
                  <span>தமிழ்</span> Tamil meaning
                </h3>
                <p>{result.tamil || "No Tamil meaning was generated."}</p>
                <button
                  type="button"
                  className="section-copy"
                  onClick={() => handleCopy("tamil", result.tamil)}
                >
                  {copiedKey === "tamil" ? "Copied Tamil" : "Copy Tamil"}
                </button>
              </article>

              <article>
                <h3>
                  <span>EN</span> English meaning
                </h3>
                <p>{result.english || "No English meaning was generated."}</p>
                <button
                  type="button"
                  className="section-copy"
                  onClick={() => handleCopy("english", result.english)}
                >
                  {copiedKey === "english" ? "Copied English" : "Copy English"}
                </button>
              </article>
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">அ</div>
              <p className={error ? "error-text" : ""}>
                {error || "Your Tamil and English meanings will appear here."}
              </p>
            </div>
          )}
        </div>
      </section>

      {examples.length > 0 && (
        <section className="examples">
          <div className="examples-heading">
            <p>TRY AN EXAMPLE</p>
            <span>From the test collection</span>
          </div>
          <div className="example-grid">
            {examples.map((example) => (
              <button
                key={example.id || example.verse.slice(0, 24)}
                type="button"
                className="example"
                onClick={() => onVerseChange(example.verse)}
              >
                <span>{example.id}</span>
                {example.verse.length > 110
                  ? `${example.verse.slice(0, 110)}...`
                  : example.verse}
              </button>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
