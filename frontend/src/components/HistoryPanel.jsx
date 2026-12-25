import React, { useState } from "react";
import { copyToClipboard } from "../api.js";

function formatDate(value) {
  if (!value) return "";
  try {
    return new Date(value).toLocaleString();
  } catch {
    return value;
  }
}

export default function HistoryPanel({
  items,
  total,
  loading,
  error,
  search,
  page,
  pageSize,
  onSearchChange,
  onPageChange,
  onRefresh,
  onLoadRecord,
  onDeleteRecord,
}) {
  const [copiedId, setCopiedId] = useState(null);
  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  async function handleCopy(record) {
    const text = `Verse:\n${record.verse}\n\nTamil meaning:\n${record.tamil}\n\nEnglish meaning:\n${record.english}`;
    await copyToClipboard(text);
    setCopiedId(record.id);
    window.setTimeout(() => {
      setCopiedId((current) => (current === record.id ? null : current));
    }, 1500);
  }

  return (
    <section className="history-section">
      <div className="history-toolbar">
        <div>
          <p className="eyebrow">MONGODB ARCHIVE</p>
          <h2>Saved translations</h2>
        </div>

        <div className="history-controls">
          <input
            type="search"
            className="search-input"
            placeholder="Search verse, Tamil, or English..."
            value={search}
            onChange={(event) => onSearchChange(event.target.value)}
            aria-label="Search saved translations"
          />
          <button
            type="button"
            className="secondary-button"
            onClick={onRefresh}
            disabled={loading}
          >
            Refresh
          </button>
        </div>
      </div>

      {error ? (
        <div className="history-message error">
          <strong>Unable to load history</strong>
          <p>{error}</p>
        </div>
      ) : loading ? (
        <div className="history-message">
          <div className="loader" />
          <p>Loading saved translations from MongoDB...</p>
        </div>
      ) : items.length === 0 ? (
        <div className="history-message">
          <div className="empty-icon">அ</div>
          <p>
            {search.trim()
              ? "No saved translations matched your search."
              : "No translations stored yet. Translate a verse to save it to MongoDB."}
          </p>
        </div>
      ) : (
        <div className="history-list">
          {items.map((record) => (
            <article key={record.id} className="history-card">
              <div className="history-card-top">
                <span className="history-time">
                  {formatDate(record.created_at)}
                </span>
                <div className="history-actions">
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => onLoadRecord(record)}
                  >
                    Open in translator
                  </button>
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => handleCopy(record)}
                  >
                    {copiedId === record.id ? "Copied" : "Copy"}
                  </button>
                  <button
                    type="button"
                    className="link-button danger"
                    onClick={() => onDeleteRecord(record.id)}
                  >
                    Delete
                  </button>
                </div>
              </div>

              <div className="history-verse">{record.verse}</div>

              <div className="history-meanings">
                <div>
                  <h4>
                    <span>தமிழ்</span> Tamil meaning
                  </h4>
                  <p>{record.tamil || "—"}</p>
                </div>
                <div>
                  <h4>
                    <span>EN</span> English meaning
                  </h4>
                  <p>{record.english || "—"}</p>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}

      {!error && total > pageSize && (
        <div className="pagination">
          <button
            type="button"
            className="secondary-button"
            disabled={page <= 0 || loading}
            onClick={() => onPageChange(page - 1)}
          >
            ← Previous
          </button>
          <span>
            Page {page + 1} of {totalPages} ({total} total)
          </span>
          <button
            type="button"
            className="secondary-button"
            disabled={page + 1 >= totalPages || loading}
            onClick={() => onPageChange(page + 1)}
          >
            Next →
          </button>
        </div>
      )}
    </section>
  );
}
