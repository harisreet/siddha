import React, { useCallback, useEffect, useState } from "react";
import {
  deleteTranslation,
  fetchExamples,
  fetchStatus,
  fetchTranslations,
  translateVerse,
} from "./api.js";
import Disclaimer from "./components/Disclaimer.jsx";
import Header from "./components/Header.jsx";
import HistoryPanel from "./components/HistoryPanel.jsx";
import TranslatorWorkspace from "./components/TranslatorWorkspace.jsx";

const PAGE_SIZE = 10;

export default function App() {
  const [activeTab, setActiveTab] = useState("translate");
  const [status, setStatus] = useState(null);
  const [examples, setExamples] = useState([]);

  const [verse, setVerse] = useState("");
  const [result, setResult] = useState(null);
  const [translating, setTranslating] = useState(false);
  const [translateError, setTranslateError] = useState("");

  const [historyItems, setHistoryItems] = useState([]);
  const [historyTotal, setHistoryTotal] = useState(0);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);

  const loadStatus = useCallback(async () => {
    try {
      const data = await fetchStatus();
      setStatus(data);
    } catch (err) {
      setStatus({
        adapter_ready: false,
        model_loaded: false,
        db_connected: false,
        error: err.message,
        db_error: err.message,
      });
    }
  }, []);

  const loadExamples = useCallback(async () => {
    try {
      const data = await fetchExamples(6);
      setExamples(data);
    } catch {
      setExamples([]);
    }
  }, []);

  const loadHistory = useCallback(
    async (nextPage = page, nextSearch = search) => {
      setHistoryLoading(true);
      setHistoryError("");
      try {
        const data = await fetchTranslations({
          limit: PAGE_SIZE,
          skip: nextPage * PAGE_SIZE,
          search: nextSearch,
        });
        setHistoryItems(data.items);
        setHistoryTotal(data.total);
      } catch (err) {
        setHistoryItems([]);
        setHistoryError(err.message);
      } finally {
        setHistoryLoading(false);
      }
    },
    [page, search]
  );

  useEffect(() => {
    loadStatus();
    loadExamples();
  }, [loadStatus, loadExamples]);

  useEffect(() => {
    if (activeTab !== "history") return;
    const timer = window.setTimeout(() => {
      loadHistory(page, search);
    }, 200);
    return () => window.clearTimeout(timer);
  }, [activeTab, page, search, loadHistory]);

  async function handleTranslate() {
    const trimmed = verse.trim();
    if (!trimmed) {
      document.getElementById("verseInput")?.focus();
      return;
    }

    setTranslating(true);
    setTranslateError("");
    setResult(null);
    try {
      const data = await translateVerse(trimmed);
      setResult(data);
      loadStatus();
    } catch (err) {
      setTranslateError(err.message);
    } finally {
      setTranslating(false);
    }
  }

  function handleClear() {
    setVerse("");
    setResult(null);
    setTranslateError("");
    document.getElementById("verseInput")?.focus();
  }

  function handleLoadRecord(record) {
    setVerse(record.verse);
    setResult(record);
    setTranslateError("");
    setActiveTab("translate");
  }

  async function handleDeleteRecord(id) {
    try {
      await deleteTranslation(id);
      if (result?.id === id) {
        setResult(null);
      }
      const nextPage =
        historyItems.length === 1 && page > 0 ? page - 1 : page;
      setPage(nextPage);
      await loadHistory(nextPage, search);
      loadStatus();
    } catch (err) {
      setHistoryError(err.message);
    }
  }

  function handleSearchChange(value) {
    setSearch(value);
    setPage(0);
  }

  return (
    <>
      <Header
        status={status}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        savedCount={status?.total_translations}
      />

      <main className="page">
        <section className="hero">
          <p className="eyebrow">CLASSICAL TEXT &amp; MODERN MEANING</p>
          <h1>
            Understand Siddha verses
            <br />
            <em>in Tamil &amp; English</em>
          </h1>
          <p className="intro">
            Paste a classical verse to receive clear modern interpretations from
            the fine-tuned Tamil language model, automatically archived in
            MongoDB.
          </p>
        </section>

        {activeTab === "translate" ? (
          <TranslatorWorkspace
            verse={verse}
            onVerseChange={setVerse}
            result={result}
            loading={translating}
            error={translateError}
            examples={examples}
            onTranslate={handleTranslate}
            onClear={handleClear}
          />
        ) : (
          <HistoryPanel
            items={historyItems}
            total={historyTotal}
            loading={historyLoading}
            error={historyError}
            search={search}
            page={page}
            pageSize={PAGE_SIZE}
            onSearchChange={handleSearchChange}
            onPageChange={setPage}
            onRefresh={() => loadHistory(page, search)}
            onLoadRecord={handleLoadRecord}
            onDeleteRecord={handleDeleteRecord}
          />
        )}

        <Disclaimer />
      </main>
    </>
  );
}
