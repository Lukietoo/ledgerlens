"use client";

import { useEffect, useRef, useState } from "react";
import { api, titleCase, usd, type Dashboard, type Txn } from "@/lib/api";
import { FixEditor } from "./FixEditor";

const PAGE = 25;
const identity = (t: Txn) => [t.date, t.description, t.amount, t.merchant_key].join("\u0000");
const dateLabel = (iso: string) => new Date(iso + "T00:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" });
const amount = (t: Txn) => (t.amount < 0 ? "−" : "+") + usd(Math.abs(t.amount));
const initial = (t: Txn) => t.merchant.trim().slice(0, 1).toUpperCase() || "·";

export function TransactionFeed({ datasetId, categories, refreshKey, onChanged, recurring }: {
  datasetId: string;
  categories: string[];
  refreshKey: number;
  onChanged: (message: string) => void;
  recurring: Dashboard["recurring"];
}) {
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<{ total: number; rows: Txn[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [selection, setSelection] = useState<string | null>(null);
  const [inspected, setInspected] = useState(false);
  const [editing, setEditing] = useState(false);
  const panel = useRef<HTMLElement>(null);
  const lastControl = useRef<HTMLButtonElement | null>(null);
  const request = useRef(0);

  useEffect(() => {
    const current = ++request.current;
    const ctrl = new AbortController();
    setLoading(true);
    const t = setTimeout(() => {
      api.transactions(datasetId, { q, category, limit: PAGE, offset })
        .then((d) => {
          if (!ctrl.signal.aborted && request.current === current) {
            setData(d); setError(null); setLoading(false);
          }
        })
        .catch((e) => {
          if (!ctrl.signal.aborted && request.current === current) {
            setError(e.message); setLoading(false);
          }
        });
    }, 180);
    return () => { ctrl.abort(); clearTimeout(t); };
  }, [datasetId, q, category, offset, refreshKey]);

  const rows = data?.rows || [];
  const selected = rows.find((r) => identity(r) === selection) || rows.find((r) => r.amount < 0) || rows[0];

  function select(row: Txn, control: HTMLButtonElement) {
    lastControl.current = control;
    setSelection(identity(row));
    setInspected(true);
    setEditing(false);
    if (window.matchMedia("(max-width: 900px)").matches) {
      requestAnimationFrame(() => {
        panel.current?.focus({ preventScroll: true });
        panel.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
      });
    }
  }

  function dismiss() {
    setInspected(false);
    setEditing(false);
    requestAnimationFrame(() => lastControl.current?.focus());
  }

  function resetSelection() {
    setSelection(null); setInspected(false); setEditing(false);
  }

  const recurringMatch = selected && [...recurring.subscriptions, ...recurring.bills].find((r) => r.merchant === selected.merchant);

  return (
    <div className="ledger-grid">
      <section className="ledger-table-card" aria-labelledby="feed-title" aria-busy={loading}>
        <div className="table-heading">
          <div><h2 id="feed-title">Transactions</h2><p className="table-subtitle">{data ? data.total.toLocaleString() + " records" : "Loading records…"} · select a merchant for its original description</p></div>
        </div>
        <div className="table-toolbar">
          <div className="search-field">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4" strokeLinecap="round"/></svg>
            <label className="sr-only" htmlFor="feed-q">Search transactions</label>
            <input id="feed-q" value={q} onChange={(e) => { setQ(e.target.value); setOffset(0); resetSelection(); }} placeholder="Search merchants" />
            {q && <button type="button" className="clear-search" aria-label="Clear search" onClick={() => { setQ(""); setOffset(0); resetSelection(); }}>×</button>}
          </div>
          <label className="sr-only" htmlFor="feed-cat">Category</label>
          <select className="category-select" id="feed-cat" value={category} onChange={(e) => { setCategory(e.target.value); setOffset(0); resetSelection(); }}>
            <option value="">All categories</option>
            {categories.map((c) => <option key={c} value={c}>{titleCase(c)}</option>)}
          </select>
        </div>
        {error && <p role="alert" className="table-feedback text-red">Couldn&apos;t load transactions: {error}</p>}
        <div className="table-scroll">
          <table className="ledger-table">
            <thead><tr><th className="date-col">Date</th><th>Merchant / description</th><th className="cat-col">Category</th><th className="amount-col">Amount</th></tr></thead>
            <tbody className={loading ? "table-loading" : ""}>
              {rows.map((r, i) => {
                const active = selected && identity(selected) === identity(r);
                return (
                  <tr key={identity(r) + i} className={active ? "active-row" : ""}>
                    <td className="date-col">{dateLabel(r.date)}</td>
                    <td>
                      <button className="merchant-button" onClick={(e) => select(r, e.currentTarget)} disabled={loading} aria-pressed={!!active} aria-controls="transaction-detail" aria-label={"Inspect " + r.merchant + ", " + dateLabel(r.date) + ", " + amount(r)}>
                        <span className="merchant-mark" data-kind={r.amount >= 0 ? "credit" : r.is_recurring ? "recurring" : "ordinary"} aria-hidden="true">{initial(r)}</span>
                        <span className="merchant-text">
                          <span className="merchant-title">{r.merchant}{r.is_recurring && <span className="repeat-mark" title="Recurring charge" aria-label="Recurring">↻</span>}</span>
                          <span className="merchant-raw raw" title={r.description}>{r.description}</span>
                          <span className="mobile-detail">{dateLabel(r.date)} · {titleCase(r.category)}{r.source === "model" && r.confidence < .8 && <span className="unsure"> · Review</span>}{r.source === "user" && " · Edited"}</span>
                        </span>
                      </button>
                    </td>
                    <td className="cat-col"><span>{titleCase(r.category)}</span>{r.source === "llm" && <span className="row-status">Claude</span>}{r.source === "user" && <span className="row-status">Edited</span>}{r.source === "model" && r.confidence < .8 && <span className="row-status unsure" title={"Model confidence " + Math.round(r.confidence * 100) + "%"}>Review</span>}</td>
                    <td className={"amount-col num " + (r.amount >= 0 ? "money-positive" : "")}>{amount(r)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {!data && loading && <p className="table-feedback">Reading the ledger…</p>}
          {data && !rows.length && <p className="table-feedback">No results. Try another merchant or category.</p>}
        </div>
        {data && <div className="table-footer"><span className="num">{data.total ? offset + 1 : 0}–{Math.min(offset + PAGE, data.total)} of {data.total.toLocaleString()}</span>
          <div className="flex gap-2"><button className="ledger-btn small" disabled={offset === 0 || loading} onClick={() => { setOffset(Math.max(0, offset - PAGE)); resetSelection(); }}>← Newer</button><button className="ledger-btn small" disabled={offset + PAGE >= data.total || loading} onClick={() => { setOffset(offset + PAGE); resetSelection(); }}>Older →</button></div>
        </div>}
      </section>
      <aside id="transaction-detail" ref={panel} className={"transaction-inspector " + (inspected ? "mobile-open" : "")} aria-label="Selected transaction" tabIndex={-1}>
        {selected ? <>
          <header className="inspector-heading"><span className="eyebrow">Selected transaction</span><button className="mobile-dismiss" onClick={dismiss} aria-label="Close transaction details">×</button></header>
          <div className="inspector-main">
            <span className="merchant-mark large" data-kind={selected.amount >= 0 ? "credit" : selected.is_recurring ? "recurring" : "ordinary"} aria-hidden="true">{initial(selected)}</span>
            <h3>{selected.merchant}</h3>
            <p className={"inspection-amount num " + (selected.amount >= 0 ? "money-positive" : "")}>{amount(selected)}</p>
            <p className="text-ink-soft text-sm">{dateLabel(selected.date)}, {selected.date.slice(0, 4)}</p>
          </div>
          <div className="inspector-content">
            <div className="inspector-block">
              <p className="eyebrow">Original bank description</p>
              <p className="inspector-raw raw">{selected.description}</p>
            </div>
            <div className="inspector-block">
              <p className="eyebrow">Decoded record</p>
              <dl className="inspector-list">
                <div><dt>Merchant</dt><dd>{selected.merchant}</dd></div>
                <div><dt>Category</dt><dd>{titleCase(selected.category)}</dd></div>
                <div><dt>Recurring</dt><dd>{selected.is_recurring ? "Yes" : "No"}</dd></div>
                <div><dt>Source</dt><dd>{selected.source === "user" ? "User correction" : selected.source === "llm" ? "Claude fallback" : "Model estimate"}</dd></div>
              </dl>
              {selected.source === "model" && <div className="confidence-block">
                <p><span>Model confidence</span><strong className="num">{Math.round(selected.confidence * 100)}%</strong></p>
                <div className="confidence-track" role="meter" aria-label="Model confidence" aria-valuenow={Math.round(selected.confidence * 100)} aria-valuemin={0} aria-valuemax={100}><span className={selected.confidence < 0.8 ? "low" : ""} style={{ width: Math.max(0, Math.min(100, selected.confidence * 100)) + "%" }}/></div>
                {selected.confidence < .8 && <p className="unsure">Worth reviewing before relying on it.</p>}
              </div>}
            </div>
            {recurringMatch && <div className="inspector-block repeating">
              <p className="eyebrow">{recurringMatch.kind === "subscription" ? "Subscription" : "Recurring bill"}</p>
              <div><strong className="num">{usd(recurringMatch.monthly_cost)}</strong> <span>per month</span></div>
              <p>{recurringMatch.charges} charges · next expected {dateLabel(recurringMatch.next_expected)}</p>
            </div>}
            {editing ? <FixEditor datasetId={datasetId} merchantKey={selected.merchant_key} merchant={selected.merchant} category={selected.category}
              onCancel={() => setEditing(false)} onDone={(m) => { setEditing(false); onChanged(m); }}/> :
              <button className="ledger-btn full" onClick={() => setEditing(true)} disabled={loading}>Edit merchant or category <span aria-hidden="true">→</span></button>}
            <p className="inspector-note">A correction applies to matching transactions, not just this line.</p>
          </div>
        </> : <div className="inspector-content"><p className="eyebrow">Transaction detail</p><p className="text-sm text-ink-soft">Select a transaction to inspect its original bank text and classification.</p></div>}
      </aside>
    </div>
  );
}
