# Portfolio demo: the statement workspace

Show the actual ledger in one continuous browser capture: raw bank text → decoded record → human review → recurring payments. The built-in statement is synthetic, and the model-only flow needs no LLM credentials.

## Setup

1. Install the pinned model as described in the README; use the actual service, not a mocked response.
2. Start the production app:
   ```bash
   LEDGERLENS_LLM=0 .venv/bin/uvicorn ledgerlens.service:app --workers 1
   cd web && npm run build && npm start
   ```
3. Open the web app in a clean browser. Select **Open demo statement**. The starting page labels its three examples as synthetic; wait until the real transaction list loads.
4. Capture system or browser video at a readable resolution. Keep the pointer visible and show actual clicks, scrolls, and typing.

## Short recording (about 24 seconds)

| Time | What to show |
| --- | --- |
| 0–3s | The sample source descriptions alongside their decoded names and categories. Click **Open demo statement**. |
| 3–9s | The transaction ledger fills in. Click an uncertain transaction (for example Pmusa on the current demo), show its original bank description and model confidence in the inspector. |
| 9–16s | Search for `Grammarly`. Show the actual matching rows, the recurring indicator, monthly cost and next expected date. |
| 16–24s | Use **Edit merchant or category** to confirm the existing name and category for this synthetic merchant. Save for all, showing the actual correction affects matching rows and updates the source label. |

Don't change the output to make the model look better. In particular, don't label a confidence percentage as measured accuracy. If the deterministic synthetic example changes, choose a different real row with the equivalent behavior instead of inventing records.

## Optional longer walkthrough

- **Review:** the model's lowest-confidence merchants, ranked by how many records a correction can affect.
- **Spending:** monthly spending across categories, using the chart hover to reveal the underlying totals.
- **Recurring:** subscriptions, bills and a forecast based on the most recent three months.
- **Ask:** only if an actual provider is configured, run a question and open its calculation trace. The model-only recording intentionally does not use the chat provider.

The README reports two distinct benchmarks. The shipped category model scores 75.3% on 14,206 held-out transactions in a third party's synthetic dataset, versus 33.9% for rules alone. Real customer data has not been evaluated. Do not describe this as real-world bank accuracy or present the generated demo statement as a real account.

Never upload a real bank statement onto a public demo or display API credentials in the recording.
