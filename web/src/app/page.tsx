"use client";

import { useEffect, useRef, useState } from "react";
import { Chat } from "@/components/Chat";
import { Recurring } from "@/components/Recurring";
import { ReviewQueue } from "@/components/ReviewQueue";
import { SpendingChart } from "@/components/SpendingChart";
import { TransactionFeed } from "@/components/TransactionFeed";
import { api, CATEGORIES, titleCase, usd, type Dashboard, type DatasetInfo } from "@/lib/api";

// The shipped model's sample output, explicitly labeled as a synthetic example.
const EXAMPLES = [
  { raw: "PURCHASE AUTHORIZED ON 03/14 SQ *BLUE BOTTLE COF OAKLAND CA S382074619283746 CARD 4821", merchant: "Blue Bottle Coffee", category: "COFFEE" },
  { raw: "CHECKCARD 0412 AMZN MKTP US*2K4AB1CD2 AMZN.COM/BILL WA 30196686274025326268433", merchant: "Amazon", category: "SHOPPING" },
  { raw: "ZILLOW RENT DES:RENT ID:63YY09OPN INDN:ANDREW ANDERSON CO ID:2369560690 WEB", merchant: "Zillow Rent", category: "HOUSING" },
];

const TABS = ["Transactions", "Review", "Spending", "Recurring", "Ask"] as const;
type Tab = typeof TABS[number];

function BookMark() {
  return <span className="brand-mark" aria-hidden="true">
    <svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round"><rect x="5" y="3.5" width="15" height="17" rx="2"/><path d="M8.5 3.5v17M12 8h4.5M12 12h4.5M12 16h3"/></svg>
  </span>;
}

function Arrow({ direction = "right" }: { direction?: "right" | "down" }) {
  return <svg aria-hidden="true" width="15" height="15" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
    {direction === "right" ? <><path d="M4 10h12M11 5l5 5-5 5"/></> : <><path d="M10 4v12M5 11l5 5 5-5"/></>}
  </svg>;
}

export default function Home() {
  const [info, setInfo] = useState<DatasetInfo | null>(null);
  const [dash, setDash] = useState<Dashboard | null>(null);
  const [source, setSource] = useState<"demo" | "upload">("demo");
  const [tab, setTab] = useState<Tab>("Transactions");
  const [loading, setLoading] = useState<"demo" | "upload" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [notice, setNotice] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploadsEnabled, setUploadsEnabled] = useState(true);
  useEffect(() => {
    api.health().then((h) => setUploadsEnabled(h.uploads_enabled !== false)).catch(() => {});
  }, []);

  async function load(start: () => Promise<DatasetInfo>, label: "demo" | "upload") {
    setLoading(label);
    setError(null);
    try {
      const i = await start();
      const d = await api.dashboard(i.dataset_id);
      setInfo(i);
      setDash(d);
      setSource(label);
      setTab("Transactions");
      setNotice(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(null);
    }
  }

  async function changed(message: string) {
    setNotice(message);
    setRefreshKey((k) => k + 1);
    if (info) {
      try {
        setDash(await api.dashboard(info.dataset_id));
      } catch (e) {
        setError((e as Error).message);
      }
    }
  }

  const o = dash?.overview;
  return (
    <main className="ledger-shell">
      <header className="ledger-header">
        <div className="brand"><BookMark /><div><span className="brand-name">Ledgerlens<span className="brand-dot">.</span></span><span className="brand-subtitle">Statement workspace</span></div></div>
        <div className="flex flex-wrap items-center gap-2">
          {info && uploadsEnabled && <button type="button" className="ledger-btn" disabled={!!loading} onClick={() => fileRef.current?.click()}>{loading === "upload" ? "Reading statement…" : "Upload CSV"}</button>}
          {info && <button type="button" className="ledger-btn" disabled={!!loading} onClick={() => load(api.demo, "demo")}>{loading === "demo" ? "Loading…" : source === "demo" ? "Reload demo" : "Open demo"}</button>}
          {!info && <span className="workspace-note">Bank statements, decoded.</span>}
          <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden"
                 onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) load(() => api.upload(f), "upload"); }} />
        </div>
      </header>

      {!info && (
        <section className="start-workspace">
          <div className="start-copy">
            <p className="eyebrow">01 / Open a statement</p>
            <h1>Give your bank statement<br className="hidden sm:inline"/> a second look.</h1>
            <p className="start-body">See who you paid, spot recurring charges, and reconcile names and spending categories from the original statement text.</p>
            <div className="start-actions">
              <button type="button" className="ledger-btn primary" disabled={!!loading} onClick={() => load(api.demo, "demo")}>{loading === "demo" ? "Decoding the demo…" : "Open demo statement"} <Arrow /></button>
              {uploadsEnabled && <button type="button" className="ledger-btn" disabled={!!loading} onClick={() => fileRef.current?.click()}>{loading === "upload" ? "Reading statement…" : "Upload a bank CSV"}</button>}
            </div>
            <p className="start-note">The demo contains a year of synthetic transactions. No bank connection required.</p>
          </div>
          <div className="example-sheet">
            <header className="sheet-heading"><div><p className="eyebrow">How the decoder works</p><h2>From statement to ledger</h2></div><span className="sample-stamp">Synthetic sample</span></header>
            <div className="example-column-labels"><span>Bank description</span><span>Decoded merchant &amp; category</span></div>
            {EXAMPLES.map((ex, i) => (
              <div key={ex.raw} className="example-row">
                <div><span className="example-number">0{i + 1}</span><p className="raw example-raw">{ex.raw}</p></div>
                <div className="example-decoded"><Arrow /><div><strong>{ex.merchant}</strong><span>{titleCase(ex.category)}</span></div></div>
              </div>
            ))}
            <footer className="sheet-note"><span className="status-dot" /> Original bank descriptions stay available alongside the cleaned records.</footer>
          </div>
        </section>
      )}
      {error && <div className="ledger-error" role="alert">{error}</div>}

      {info && o && dash && (
        <section className="statement-workspace" key={info.dataset_id}>
          <div className="statement-title">
            <div>
              <p className="eyebrow">{source === "demo" ? "Synthetic demo" : "Imported statement"} <span className="tiny-divider" /> {o.transactions.toLocaleString()} transactions</p>
              <h1>{source === "demo" ? "Demo statement" : "Your statement"}</h1>
              <p className="statement-date">{fmtDate(o.first_date)} – {fmtDate(o.last_date)}</p>
            </div>
            <div className="statement-summary">
              <div><span>Income</span><strong className="num money-positive">{usd(o.total_income, false)}</strong></div>
              <div><span>Spending</span><strong className="num">{usd(o.total_spending, false)}</strong></div>
              <div><span>Recurring / month</span><strong className="num">{usd(dash.recurring.subscriptions_monthly_total + dash.recurring.bills_monthly_total, false)}</strong></div>
            </div>
          </div>
          <nav className="workspace-nav" aria-label="Statement views">
            {TABS.map((t) => <button key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>{t}</button>)}
          </nav>
          <div className="notice" role="status" aria-live="polite" hidden={!notice}>{notice}</div>
          <div hidden={tab !== "Transactions"}>
            <TransactionFeed datasetId={info.dataset_id} refreshKey={refreshKey} onChanged={changed}
                             categories={[...CATEGORIES].sort()} recurring={dash.recurring} />
          </div>
          {tab === "Review" && <div className="work-section"><ReviewQueue datasetId={info.dataset_id} refreshKey={refreshKey} onChanged={changed} /></div>}
          {tab === "Spending" && <div className="work-section"><SpendingChart data={dash} /></div>}
          {tab === "Recurring" && <div className="work-section recurring-view"><Recurring data={dash} /></div>}
          <div className="work-section chat-view" hidden={tab !== "Ask"}><Chat datasetId={info.dataset_id} /></div>
        </section>
      )}
    </main>
  );
}

function fmtDate(iso: string) {
  return new Date(iso + "T00:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}
