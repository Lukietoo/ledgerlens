# Ledgerlens

Turns messy bank transaction strings into clean, structured data:

```
PURCHASE AUTHORIZED ON 03/14 SQ *BLUE BOTTLE COF OAKLAND CA S38207461 CARD 4821
  -> merchant: Blue Bottle Coffee   category: COFFEE   processor: Square   recurring: no
```

Every fintech (SoFi, Plaid, Ramp, Copilot...) needs this layer before it can
build budgeting, underwriting, or fraud features on top. Ledgerlens is a
classic-ML pipeline (normalizer → merchant resolver → stacked category model →
recurring detector), with an LLM planned only as a fallback for low-confidence cases.

**Status:** all 6 weeks built; week 6 made it [scale out on Kubernetes](#week-6-scale-out-redis-kubernetes-observability). The writeup is [docs/WRITEUP.md](docs/WRITEUP.md), the model card is [docs/MODEL_CARD.md](docs/MODEL_CARD.md), and the demo script is [docs/DEMO.md](docs/DEMO.md).

| on merchants never seen in training | rules baseline | Ledgerlens |
|---|---|---|
| category accuracy | 53.5% | **84.4%** (87.5% with the full merchant directory) |
| category macro-F1 | 0.583 | **0.699** |
| accuracy, leak-free slice ([why](#leakage-check)) | 42.8% | **81.6%** |
| **independent benchmark**: a third party's 68K-row dataset, merchants never seen ([why](#independent-benchmark-someone-elses-data)) | 33.9% | **75.3%** (macro-F1 0.735; 39.2% before training on a second source) |
| independent benchmark, **model + Claude Haiku 5.5 fallback** (1,988 rows, equal per category) | – | **90.3%** (macro-F1 0.910), up from 73.8% model-only; $0.027 measured |
| merchant name exactly right (all / known chains) | 46.8% / 50.1% | **87.5% / 94.3%** |
| throughput (4 workers, M1 laptop) | – | **11.5K txns/s**, p95 38 ms per 100-txn batch |
| bank statement formats never seen in training¹ | – | **78.6%** category (vs 78.2% on seen formats) |
| user corrections (unseen merchants)¹ | – | **each fix repairs ~6 transactions**; 3 fixes: 81% → 94% |
| hybrid with Claude Haiku 5.5 fallback (400 unseen txns)¹ | – | **91.2% category / 82.2% merchant**, matching Haiku-only (91.5% / 83.8%) |
| serving cost per 1M txns | – | ≈ $0.004 model only · **≈ $0.56–1.13 hybrid** (cached) · $26 Haiku-only |
| small-request latency (pandas-free fast path) | – | **1.3 ms p50** for one transaction (7.8× faster), identical outputs |
| Kubernetes chaos test in CI (pod deleted + pod force-killed under load) | – | **0 failed of 13,938 requests**; HPA scaled 3 → 8 replicas |

Mean of 3 seeds. Every dataset here is synthetic; the independent benchmark is someone else's synthetic
data, which is the closest public substitute for real bank data (none with raw descriptors is public).
¹ measured on the previous model (model-v2, trained on my data only).

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m ledgerlens.synth        # ~216K labeled txns -> data/synthetic/
.venv/bin/python -m ledgerlens.evaluate     # week-1 rules baseline -> results/
.venv/bin/python -m ledgerlens.train        # week-2 model + ablations (~3 min) -> results/, models/
.venv/bin/pytest -q
```

```python
from ledgerlens.pipeline import Enricher
Enricher.load().enrich(df)   # df: description, amount, date[, user_id]
# -> merchant, merchant_in_directory, category, confidence, is_recurring, processor
```

```bash
.venv/bin/uvicorn ledgerlens.service:app --workers 4          # API on :8000, model only
LEDGERLENS_LLM=1 .venv/bin/uvicorn ledgerlens.service:app     # + LLM fallback (needs Anthropic credentials)

curl -s localhost:8000/v1/enrich -H 'content-type: application/json' -d '{"transactions": [
  {"description": "PURCHASE AUTHORIZED ON 03/14 SQ *BLUE BOTTLE COF OAKLAND CA S38207461 CARD 4821",
   "amount": -6.50, "date": "2026-03-14"}]}'
```

## Layout

| path | what |
|---|---|
| `ledgerlens/taxonomy.py` | 18 categories (roughly Plaid's primary categories) |
| `ledgerlens/resources/merchants.csv` | 266 chain merchants with real-world descriptor variants, price ranges, rail (card/ACH) |
| `ledgerlens/resources/entities.csv` | P2P rails, card issuers, brokerages, payroll processors |
| `ledgerlens/normalize.py` | deterministic descriptor cleanup (stage 1) |
| `ledgerlens/synth.py` | synthetic user/transaction simulator + noise model |
| `ledgerlens/baseline.py` | rules-only category + recurring baselines |
| `ledgerlens/resolver.py` | char n-gram TF-IDF merchant resolver with abstention |
| `ledgerlens/features.py` | format / amount / user-history features |
| `ledgerlens/model.py` | text model + out-of-fold stacking + LightGBM |
| `ledgerlens/train.py` | multi-seed training, ablations, resolver eval |
| `ledgerlens/pipeline.py` | `Enricher`: inference over a batch of transactions; LLM fallback routing |
| `ledgerlens/service.py` | FastAPI app: `POST /v1/enrich`, datasets, agent, `/healthz`, `/readyz`, `/metrics` |
| `ledgerlens/fastpath.py` | pandas-free inference for small requests (identical outputs, 7.8× lower p50) |
| `ledgerlens/state.py` | shared state in Redis (statements, LLM cache, rate limits, spend cap) or in-process |
| `ledgerlens/metrics.py` | Prometheus metrics: per-route latency and status, enrich path, LLM spend |
| `Dockerfile`, `web/Dockerfile` | multi-stage, non-root images; the model is SHA-256-verified at build time |
| `compose.yaml` | full stack locally: API (4 workers) + Redis + dashboard + Prometheus + Grafana |
| `deploy/` | Kubernetes (kustomize): Deployments, probes, HPA, PDB, Prometheus pod discovery, Grafana; chaos test |
| `loadtest/run_scaling.py` | worker-scaling + kill-a-worker load tests against real Redis |
| `ledgerlens/llm.py` | Claude fallback classifier (batched, structured outputs, refusal fallbacks) |
| `ledgerlens/routing.py` | confidence calibration + threshold sweep |
| `ledgerlens/llm_eval.py` | LLM-only vs model-only vs hybrid eval (dry-run unless `--yes`) |
| `ledgerlens/cost.py` | cost per 1M transactions from measured throughput and tokens |
| `loadtest/locustfile.py` | locust load test against the API |
| `ledgerlens/statements.py` | bank CSV parser (column aliases, split debit/credit columns; rejects nonfinite/unknown amounts) |
| `ledgerlens/finance.py` | deterministic analytics: spending, recurring, forecast (the agent's tools) |
| `ledgerlens/agent.py` | Claude finance agent: tool loop, trace, guardrails |
| `ledgerlens/guards.py` | public-deploy guards: per-client rate limits, daily LLM spend cap |
| `scripts/fetch_model.py` | download + SHA-256-verify the model for deploys (or train) |
| `ledgerlens/format_eval.py` | leave-one-bank-format-out evaluation (unseen statement formats) |
| `ledgerlens/boilerplate.py` | learns a bank's wrapper words from one statement, no labels (used for merchant names) |
| `ledgerlens/corrections_eval.py` | simulated users fixing mistakes via the product's own code; community lift |
| `ledgerlens/agent_eval.py` | 42-question agent eval with independent ground truth (97.6% on Haiku 5.5) |
| `web/` | Next.js dashboard: decode hero, spending chart, transaction feed, recurring, chat |
| `ledgerlens/evaluate.py` | metrics on synthetic test split and/or real labeled set |
| `scripts/label.py` | CLI to hand-label your own bank exports |

## Synthetic data

`synth.py` simulates 300 users × 12 months. Each user has a home city, one bank
(which fixes the statement format), an employer, 2–7 subscriptions,
utilities, rent, maybe loans/gym, and "favorite" stores with Zipf-like loyalty.
Some months include trips with spend in another city. About 216K transactions
across about 1,000 merchants (266 chains + ≈760 generated local businesses and templates).

### Noise model

What real descriptors look like, and what the generator reproduces:

| effect | example | why it happens |
|---|---|---|
| 22-char name / 13-char city fields | `LULULEMON ATHLETICA #5 LONG ISLAND C NY` | ISO 8583 card-acceptor field widths |
| processor prefix | `SQ *`, `TST* `, `CLV*`, `PAYPAL *` | Square / Toast / Clover / PayPal are the merchant of record |
| store numbers | `COSTCO WHSE #8873`, `STARBUCKS STORE 05412` | per-location merchant IDs (stable per user) |
| online merchants | `NETFLIX.COM 866-579-7172 CA`, `HELP.UBER.COM` | phone/URL replaces city |
| marketplace ref codes | `AMZN MKTP US*2K4AB1CD2` | per-order references |
| bank wrappers | `PURCHASE AUTHORIZED ON 03/14 … S382… CARD 4821`, `CHECKCARD 0413 … <23 digits>`, `POS DEBIT`, fixed-width, Title Case | each bank formats differently |
| ACH | `ZILLOW RENT DES:RENT ID:… INDN:… CO ID:… WEB`, `… PPD ID: 1234567890` | 16-char NACHA company name + entry description, stable per payer |
| abbreviations | `WHOLEFDS`, `BLUE BTL COF`, `SOUTHWES`, `VZWRLSS*APOCC VISB` | merchants pick their own short names |
| P2P / payroll / fees | `ZELLE TO DANIEL LEE ON 07/08 REF # PP05…`, `GUSTO PAYROLL PPD ID:` | separate templates |
| no category hint | `SQ *JADE PEARL PALO ALTO CA` (it's a restaurant) | ~30% of local merchant names |
| price points | $15.49, $11.99, $20.00 | subscriptions end in .99 / .49 / .00 (see lesson 3 below) |

### Splits

The split is by **merchant** and stratified by category (70/15/15). No test
merchant ever appears in training, so test numbers measure generalization to
*new* merchants, not memorization.

## Week 1: rules baseline

Synthetic test split, unseen merchants ([full report](results/baseline_synthetic_test.md)):

| metric | value |
|---|---|
| category accuracy | 53.5% |
| category macro-F1 | 0.583 |
| rule coverage (anything matched) | 60.8% |
| merchant exact match (normalizer only) | 46.8% |
| recurring precision / recall / F1 | 0.977 / 0.888 / **0.930** |

Rules are precise but don't cover enough. 39% of transactions match no rule, and GAS and HOUSING get
0 recall on unseen merchants because brand-name rules don't transfer.

## Week 2: merchant resolver + stacked category model

```
cleaned descriptor ──char/word TF-IDF──> logistic regression ──> 18 class probs ─┐
raw format (processor, ACH entry type, online) + amount + per-user history ──────┤
rules-baseline prediction ───────────────────────────────────────────────────────┼─> LightGBM
merchant resolver (similarity, matched merchant's category, top-5 votes) ────────┘
```

**Merchant resolver.** The directory stands in for a production merchant DB and holds each chain's
canonical name plus *one* descriptor. Every other alias is held out, so `BLUE BTL COF`, `SWEETGRN` and
`VZWRLSS` have to be fuzzy-matched (char 2–4-gram TF-IDF, cosine). Below a confidence threshold
(tuned on val) the resolver abstains and returns the cleaned name, which is the right call for
the long tail of local businesses.

**Stacking without leakage.** Text-model probabilities and resolver features for training rows
are produced out-of-fold (GroupKFold over *merchants*). In each fold, 80% of the held-out
merchants are also hidden from the directory, so LightGBM learns how much to trust a resolver match.

### Results ([full report](results/week2.md), mean ± std over 3 seeds)

| model (test split, unseen merchants) | accuracy | macro-F1 | leak-free acc | local merchants |
|---|---|---|---|---|
| Rules baseline (week 1) | 53.5% | 0.583 | 42.8% | 44.2% |
| TF-IDF + logistic regression | 65.4% | 0.552 | 73.7% | 70.0% |
| LightGBM: text + format + amount | 67.4% ± 0.2 | 0.578 | 74.4% | 77.9% |
| + user history | 77.3% ± 2.6 | 0.647 | 81.2% | 90.1% |
| + rules prediction as a feature | 85.8% ± 0.2 | 0.716 | 83.2% | 89.8% |
| **+ merchant resolver (full model, shipped)** | **84.4% ± 0.2** | **0.699** | **81.6%** | 88.3% |
| full model, first-seen txn (no history) | 81.5% ± 0.2 | 0.683 | 78.6% | 79.2% |

Model-v3, trained on my synthetic data plus the third-party benchmark's training merchants (see
[Independent benchmark](#independent-benchmark-someone-elses-data)); the test split is my own.

With the full merchant directory available (production setting), the full model reaches **87.5% ± 0.6**.
Merchant resolution goes from **46.8% → 83.5%** exact match overall (**94.1%** on known chains); with the Week 5
boilerplate learner, **87.5%** (94.3%).
**In the cold regime the resolver costs 1.4 points** (84.4% ± 0.2 vs 85.8% ± 0.2 without it): it
can't match a merchant the directory doesn't have, and a near-miss match can mislead. It earns its place in the warm
regime (87.5%) and in merchant names, so the shipped model keeps it and the headline reports the shipped model.
Inference takes about 25 ms for a small batch on a laptop (see the Week 3 load test).

### What I learned (the parts worth talking about)

1. <a id="leakage-check"></a>**My own rules leaked into the "unseen" test set.** Feeding the
   rules' prediction to LightGBM was the single biggest jump (+20 pts). But I wrote those rules
   while looking at the merchant list, and keywords like `NETFLIX`, `AIRBNB` and `TICKETMASTER` name 9
   test merchants (23% of test txns). `baseline.is_brand_match` flags rule hits on brand words
   (not generic ones like `COFFEE`, and not city names: the `BERKELEY` tuition rule also fires on
   *purchases in Berkeley*, a real baseline bug). The **leak-free column** excludes those
   merchants. It's the honest generalization number, and the model still gains +33 pts there.
2. **Train/serve skew.** A "how many users share this merchant" feature helped offline but is
   ~1 for a single user's upload at inference. It was removed. **History dropout** (blanking
   per-user history on 20% of training rows) makes first-seen transactions work: 73.1% with no history at all.
3. **The model learned a bug in my generator.** A smoke test classified a $15.49 Netflix charge as
   DINING. The generator priced every subscription at $x.99, so the model learned ".99 ⟹
   subscription". I fixed the generator to use realistic price endings. Synthetic data needs its own QA.
4. **Generic payment words fool string matching.** `SOFI TECHNOLOGI PAYROLL` resolved to "ADP" on
   the word PAYROLL. The resolver now ignores payment-type words (PAYROLL, AUTOPAY, PMT...).
5. **Seed variance is real.** Single runs moved ±1–2 pts, enough to flip which of two rows looks best. Warm-directory
   results vary ±3.2 between seeds. That's the next thing to fix.

Selection caveat: the 80% hide rate was chosen after comparing two settings (50% vs 80%) on the
test split. At 50% the resolver lowered cold accuracy by 3 pts; at 80% it's neutral. An earlier version of this
README said the full model was best in the cold regime. That stopped being true after the Week 4 city fix,
so the claim was dropped.

Remaining errors are mostly genuinely ambiguous: renters insurance billed monthly looks like a
subscription, Dave & Buster's is food *and* entertainment, and a Tesla Supercharger
charge has no obvious hint.

## Week 3: serving, load test, LLM fallback, cost

```
POST /v1/enrich ──> Enricher (normalizer → resolver → LightGBM) ──> confident + merchant in directory ──> response
                                                                 └─> confidence < 0.8 OR merchant unknown
                                                                     ──> per-merchant cache ──hit──> response
                                                                                            └─miss─> Claude (batched,
                                                                     structured output, category enum) ──> cache ──> response
```

### Load test ([locust](loadtest/locustfile.py), 4 uvicorn workers, M1 laptop, locust on the same machine)

| workload | concurrency | throughput | p50 | p95 | p99 | errors |
|---|---|---|---|---|---|---|
| 1 txn / request | 4 users | 213 req/s | 13 ms | 17 ms | 26 ms | 0 |
| 100 txns / request | 4 users | **11,500 txns/s** | 26 ms | 38 ms | 73 ms | 0 |
| 1 txn / request | 32 users (saturated) | 279 req/s | 110 ms | 170 ms | 200 ms | 0 |
| 100 txns / request | 32 users (saturated) | 9,800 txns/s | 260 ms | 740 ms | 1.3 s | 0 |

Each request has about 9 ms of fixed overhead (mostly pandas). Batching amortizes it, and that's the lever for real-time
single-transaction latency later.

### When to call the LLM ([routing report](results/week3_routing.md))

The production path reproduces the training numbers (cold 80.6%, warm 85.1%), so there's no train/serve skew.
Sweeping a confidence threshold:

| route to LLM below 0.8 | traffic routed | model acc on rows it keeps | hybrid ceiling (perfect LLM) |
|---|---|---|---|
| cold directory | 22.8% | 88.7% | 91.2% |
| warm directory | 15.7% | 92.7% | 93.9% |

**Limit of confidence routing:** the model is somewhat overconfident (ECE ≈ 0.07). The 0.9–1.0 bin holds
most of the traffic at 89% accuracy (cold), so a *confident* mistake (renters insurance → SUBSCRIPTIONS)
never reaches the LLM. Better calibration, or routing on "merchant not in directory", is the next lever.

### LLM fallback design ([llm.py](ledgerlens/llm.py))

- 25 transactions per request, with `output_config.format` constrained to a JSON schema whose category field is the
  18-value enum, so every response parses and every category is valid.
- The model's guess goes along as a hint ("these rows were sent to you because it was unsure").
- `effort: "low"`: this is classification, not reasoning-heavy work.
- Server-side refusal fallbacks (`fallbacks: "default"`) are on. If the chain still refuses, the rows keep the model's answer.
- A merchant found in the directory is never overwritten by the LLM's name. On confident rows the LLM supplies the
  name only, and the model's category stands (measured: taking the LLM's category there costs 2 pts).
- One LLM lookup per merchant key, cached across requests (in-process today; Redis/Postgres in production,
  where confirmed names would also be written back into the directory).
- Defaults to `claude-opus-5-5`; any model in `PRICES` can be passed (`LEDGERLENS_LLM_MODEL`, `--model`).

### Measured: model vs LLM vs hybrid ([report](results/week3_llm_claude-haiku-5-5.md))

400 unique test descriptions (cold directory, unseen merchants), Claude Haiku 5.5, 25 txns per request:

| strategy | category acc (95% CI) | merchant exact (95% CI) | LLM calls on this sample |
|---|---|---|---|
| Ledgerlens model only | 76.5% [72.1–80.4] | 40.5% [35.8–45.4] | 0 |
| Haiku only | 91.5% [88.4–93.9] | 83.8% [79.8–87.0] | 400 txns |
| hybrid v1: LLM on low-confidence rows | 91.2% [88.1–93.6] | 52.8% [47.9–57.6] | 66 merchant keys |
| **hybrid v2: + merchants not in directory, LLM names only** (shipped) | **91.2%** [88.1–93.6] | **82.2%** [78.2–85.7] | 190 merchant keys |
| hybrid v2 variant: also take the LLM's category on those rows | 89.2% [85.8–91.9] | 82.2% [78.2–85.7] | 190 merchant keys |

0 refusals and 0 unparseable responses. Both runs together cost $0.02.
Unique descriptions over-weight hard, rare rows, which is why model-only reads 76.5% here vs ~81% on all traffic.
**This eval ran on the model from before the Week 4 city fix** (re-running it costs ~$0.02 and needs an API key).
Hybrid v1 first measured 92.0% with one LLM answer per *description*. It now uses one answer per *merchant key*
(cached), which reads 91.2%; that difference is within noise.

**What this says, plainly:**
- **An off-the-shelf small LLM beats my model by 15 points** on merchants it has never seen. Part of that is world
  knowledge: it already knows what "SWEETGRN" is, and the synthetic chains are real brands.
- **Hybrid v2 matches Haiku-only on both category and merchant name** (within the CIs). It sends the LLM only
  low-confidence rows and merchants missing from the directory, and only *once per merchant* thanks to the cache.
- **v1 left merchant names on the table** (52.8%). Unseen chains the model categorized *confidently* never
  reached the LLM, so they kept a cleaned descriptor ("Sweetgrn") as their name. Routing on "not in directory"
  fixed it: **+29 pts merchant accuracy at the same category accuracy**.
- **Don't take the LLM's category when the model is confident.** It *lowered* accuracy (91.2% → 89.2%). On confident
  rows the model's category is right ~87% of the time (cold) and ~98% (warm), so the LLM is there for names.

### Cost per 1M transactions ([cost report](results/week3_cost.md))

LLM answers are cached per merchant key (cleaned merchant + money in/out), so a merchant costs one call the
first time it's seen and nothing after. Over a year of test traffic that's **4.4 LLM calls per 100 txns
(cold) / 2.1 (warm)** for hybrid v2, even though it *routes* 96% / 35% of rows.

| | per 1M txns |
|---|---|
| Ledgerlens model only (measured throughput, assumes $0.04/vCPU-hour) | **≈ $0.004** |
| **hybrid v2 + cache, Haiku 5.5** (measured tokens: 103 in / 31 out per txn) | **≈ $0.56 warm / $1.13 cold** |
| hybrid v1 without cache, Haiku 5.5 | ≈ $4.08 / $5.92 |
| Haiku 5.5 only | ≈ $26 |
| hybrid v2 + cache / LLM-only, Opus 5.5 | ≈ $31–61 / $1,381 (est.) |

(est.) = token counts estimated before any API call. Cache rates come from 300 synthetic users; real traffic from
more users repeats merchants more, so they're conservative. Re-run with a different model:

```bash
.venv/bin/python -m ledgerlens.llm_eval                                      # dry run: plan + cost estimate
.venv/bin/python -m ledgerlens.llm_eval --yes --model claude-haiku-5-5       # ~$0.02 for 400 txns
.venv/bin/python -m ledgerlens.cost                                          # re-prices with measured tokens
```

## Week 4: dashboard + finance agent

```bash
.venv/bin/uvicorn ledgerlens.service:app --workers 1     # API on :8000 (chat needs ANTHROPIC_API_KEY)
cd web && npm install && npm run dev                      # dashboard on :3000, proxies /api -> :8000
```

**Dashboard** ([web/](web/src/app/page.tsx), Next.js 15 + Tailwind + Recharts). Upload a bank CSV or load a
demo account (one synthetic user, 12 months, deterministic so the demo video is reproducible). It shows:
- a hero that decodes a real line from the statement (`AMZN MKTP US*2K4AB1CD2` → Amazon),
- spending by month, stacked by category,
- the transaction feed: the bank's raw text under each clean merchant, an amber "Claude" tag where the LLM
  named it, and an "unsure" tag below the confidence threshold,
- subscriptions, bills, and next month's forecast,
- a chat panel.

Uploaded statements are held **in memory only** (bounded store, oldest evicted), never written to disk or logged.
Because of that, the dataset endpoints need a single worker; scaling out would need a shared store (Redis).

**Agent** ([agent.py](ledgerlens/agent.py)). Claude with six tools over deterministic pandas analytics
([finance.py](ledgerlens/finance.py)): overview, spending by category, monthly spending, transaction search,
recurring charges, and a cash-flow forecast.
- **The model never does arithmetic.** Every number in an answer comes from a tool, and the chat panel shows
  which calculations ran.
- Strict tool schemas. Refusal fallbacks on.
- Transaction text is treated as data: a Venmo memo saying "ignore previous instructions" is not an instruction.
- "Spending" excludes transfers (card payments, P2P, brokerage) to avoid double counting.
- A hand-written tool loop rather than the SDK's beta tool runner, because the UI needs a per-call trace and the
  tests inject a scripted fake client.

**Agent eval** ([agent_eval.py](ledgerlens/agent_eval.py), 42 questions). Spend by category and month,
merchant totals and visit counts, monthly averages, income, the biggest purchase, peak months, subscriptions,
rent and the forecast. Ground truth is computed with plain pandas, **independently of the agent's tools**, so a
buggy tool can't grade itself correct. Grading: the exact figure (within max($0.50, 0.5%)), count, merchant
or month must appear in the reply.

```bash
.venv/bin/python -m ledgerlens.agent_eval                                 # dry run: writes questions, estimates cost
.venv/bin/python -m ledgerlens.agent_eval --yes --model claude-haiku-5-5  # ~$0.04; Opus 5.5 ~$1.50
```

**Results on Claude Haiku 5.5 ([report](results/week4_agent_claude-haiku-5-5.md)): 41/42 correct (97.6%).** Avg 1.2 tool calls, 3.2 s (p95 6.3 s), **$0.0008 per question**; 0 tool errors, 0 refusals; the whole run cost $0.03.

| question type | accuracy | n |
|---|---|---|
| dollar amounts | 96.6% | 29 |
| counts | 100% | 5 |
| merchant names | 100% | 5 |
| months | 100% | 3 |

**The one miss was a tool-design bug, not the model.** Asked about typical monthly income, the agent called
`monthly_spending(category="INCOME")`. Income isn't spending, so the tool returned $0 for every month with no
warning, and the agent concluded the income was miscategorized. The tool now rejects non-spending categories
with an error that names the right tool (`cashflow_forecast`, or `search_transactions` with `direction='in'`),
and a regression test covers it. The fix is unit-tested but not yet re-run against the API.

The first attempt at this eval never reached the model: the API rejected the tool schemas (an optional enum
declared as `type: ["string", "null"]`). The fake-client tests couldn't catch that, so a schema-shape test
now does.

### Bugs this week's end-to-end check caught

- **A Week 1 normalizer bug.** 9 of 71 gazetteer cities (New York, Dallas, Minneapolis...) sat at a line break
  in the source string and kept their indentation, so they never matched. In the dashboard, a pilates studio,
  a gas station and a café in New York all resolved to "New York Times". Fixed, regression-tested, and every
  offline number in this README re-run.
- **Card autopay counted as a subscription.** A monthly transfer looked recurring; it's now excluded, since it
  pays for spending already counted.

## Week 5: deploy

One [Render blueprint](render.yaml) deploys the API and the dashboard; [CI](.github/workflows/ci.yml) runs the
tests and the web build on every push. CI needs no API key: the tests use a fake LLM client.

**Public-demo safety.** On a public server the chat endpoint spends real money and uploads would be strangers'
bank data, so the blueprint turns uploads off, limits chat to 6 requests/minute per client, and caps LLM spend at
$2/day ([guards.py](ledgerlens/guards.py)). Past the cap, enrichment falls back to model-only and chat returns a
clear 503. Keys live in Render's dashboard, never in the repo.

**The model artifact.** Training needs about 600 MB of RAM, more than a free build box has, so the trained model
ships as a GitHub release asset. It's a pickle, and loading a pickle runs code, so
[fetch_model.py](scripts/fetch_model.py) downloads it over HTTPS and refuses to install it unless its SHA-256
matches [model.sha256](model.sha256), which is committed with the code. With no URL set, it trains instead.

Steps:

1. Push the repo to GitHub, then publish the model and pin its checksum:
   `scripts/release_model.sh model-vN` (needs `gh auth login`; commit the updated `model.sha256`). The current release
   is [model-v3](https://github.com/Lukietoo/ledgerlens/releases/tag/model-v3) (trained on my data plus a third party's;
   see [the independent benchmark](#independent-benchmark-someone-elses-data)); a deploy pointing at an older
   release fails its checksum check and refuses to install, by design.
2. In Render: **New → Blueprint**, pick the repo. When prompted, paste `ANTHROPIC_API_KEY`, the
   `LEDGERLENS_MODEL_URL` that the release script printed, and `LEDGERLENS_API`: the API service's public URL,
   normally `https://ledgerlens-api.onrender.com` (check it on the `ledgerlens-api` page; Render adds a suffix if the
   name is taken). It has to be the public URL: free web services can't receive private-network traffic.
3. Open the `ledgerlens-web` URL and click **Try it on a demo account**. If the API was asleep, the first click shows
   "The API is waking up"; it's ready about 30–60 s later.

Free Render services sleep when idle; the first request after a nap takes about 30–60 s.

## Unseen bank formats

Synthetic data's obvious weakness is "it only works on the formats you generated." So the test holds out entire
*banks*: for each of the 7 card-statement formats and 4 ACH formats, [format_eval.py](ledgerlens/format_eval.py)
retrains the full model with every user of that format removed, then scores those users' transactions
([full report](results/week5_formats.md)).

The catch: the normalizer has a hand-written rule for each format (strip `PURCHASE AUTHORIZED ON …`), so a held-out
format isn't really unseen. Each format is therefore scored twice: with its rule on (**the model never saw it**) and
with its rule switched off (**nobody saw it**, as if a new bank showed up tomorrow).

| card formats, row-weighted | category (unseen merchants) | merchant name (known merchants) |
|---|---|---|
| control: users whose format the model trained on | 78.2% | 89.6% |
| **model never saw the format** | **78.6%** | **89.6%** |
| nobody saw it: format rule off, learner off | 75.7% | 28.9% |
| **nobody saw it: format rule off, learner on (shipped)** | 75.7% | **86.4%** |

- **The ML model generalizes to new statement formats:** no measurable loss.
- **The hand-written cleanup was the fragile part.** Without its rule, the bank's wrapper text stays in the merchant
  name, and merchant accuracy collapses to 29%.
- **So I replaced the need for the rule.** [boilerplate.py](ledgerlens/boilerplate.py) learns a bank's wrapper words
  from the statement itself, with no labels and no format knowledge. A bank's boilerplate appears across many
  *different* merchants (`PURCHASE`, `CHECKCARD`, `POS DEBIT`, the home city, the account holder's name), while a real
  merchant word repeats only within its own few store variants, however often you shop there. It brings merchant
  names on a never-seen bank back from 29% to 86%.

### Turning it on: names yes, categories no

Switching the learner on went through a no-regression gate: retrain on 3 seeds and compare every committed number.

1. **Stripping the raw text broke the hand-written rules.** They anchor on the very words the learner removes: a
   trailing state code is how a city gets stripped, and `PURCHASE AUTHORIZED ON` is how the date in front of `SQ *`
   goes. A dataset-wide invariant check ("the learner may only remove words") found **15% of rows *gaining* words**,
   like "LOWES" → "LOWES SAN DIEGO". Fix: the learner runs on the normalizer's *output*. Now 0 of 216,336 rows gain
   a word.
2. **Feeding the learner's output to the category model hurt.** Names improved, but category accuracy on formats
   the model already knew dropped 1–3.5 points, beyond seed noise. That failed the gate.
3. **Shipped: names only.** Category features keep exactly the text the model trained on; only merchant naming
   (and the LLM cache key) uses the learner's output. The re-run gate changed **0 of 49 category metrics**, and names
   improved everywhere:

| merchant name, exact match | before | learner on (names only) |
|---|---|---|
| overall, warm directory | 83.5% | **87.5%** |
| overall, cold (unseen merchants) | 44.2% | **56.7%** |
| local businesses | 44.4% | **64.7%** |
| known chains | 94.1% | 94.3% |

Cleaner names also group better in the LLM cache: 2.13 calls per 100 transactions (warm), down from 2.26.

Caveats: single seed for the format test; the control is a different set of users than the held-out ones, so
per-format gaps of a few points are population noise (`card:plain` even scores higher unseen). ACH formats are near
99% on category; the two ACH formats without standard markers (`wf`, `plain`) lose 6–8 points on small slices
(~200 rows each). The LLM-fallback and agent evals predate the learner; their categories are unaffected, but merchant
names in them would now be better.

This work also caught two smaller bugs: the evaluation briefly counted Starbucks *purchases* as payroll (Starbucks is
also an employer in the data), and the normalizer removed dates too late for a processor prefix to be found once a
wrapper was gone (`03/14 SQ *BLUE…`). Both are fixed and tested; neither changes any existing output.

## User corrections

Fix a merchant once, and every transaction from it is fixed: the name, the category, and everything downstream
(spending totals, subscriptions, the agent's answers). Corrections are keyed by merchant (the cleaned name plus money
in or out), the same key the LLM cache uses. A **"Double-check these"** list ranks merchants by *rows affected ×
how unsure the model is*, so the first look does the most good ([finance.py](ledgerlens/finance.py)
`apply_correction` / `review_queue`; API: `GET /review`, `POST /corrections`).

**Measured** ([corrections_eval.py](ledgerlens/corrections_eval.py), [report](results/week5_corrections.md)). Simulated
users correct their own transactions at merchants the model never saw, through the same `Ledger` code the API calls:

| corrections per user | category | merchant names |
|---|---|---|
| 0 | 80.6% | 47.9% |
| 1 | 86.4% | 63.1% |
| 3 | 93.9% | 78.3% |
| 5 | 98.2% | 85.9% |

- **Each fix repairs about 6 transactions** (6.3 with the review list, 5.5 when fixing whatever you happen to notice).
- **Community corrections:** if half the users each make *one* review action, the other half go from 79.7% to
  **90.9%** category accuracy without doing anything.

Read these with their scale. Each user has a median of only **10 distinct unseen merchants**, so 5 fixes covers
half of them, and the curve is steep partly because the tail is short. The community number reflects a dense
synthetic population (the median unseen merchant is shared by 5 of 300 users); a real long tail is sparser. Simulated
users are always right, so production community corrections would need agreement from several users, plus abuse
protection, before applying to anyone else. Per-user corrections don't need that.

## Independent benchmark: someone else's data

Every number above used to come from data my own generator made, which is like writing the exam you
grade yourself on. A model can look good just by learning that generator's habits. Real bank
transactions with raw descriptors and labels aren't public, so the next best test is **someone
else's** generator: [DoDataThings/us-bank-transaction-categories-v2](https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2)
(MIT, 68K rows, 500+ real merchant names, 8 US statement styles). The file is pinned by revision and
SHA-256, and the category mapping was written before anything was scored
([external_eval.py](ledgerlens/external_eval.py)).

**It exposed a real generalization gap.** The model trained on my data alone scored **40.4%**, no
better than the hand-written rules (41.1%). It had never seen `OVERDRAFT FEE`, `MTG PMT PENNYMAC`,
`JBG SMITH RENT` or `CITGO #16776`. Its confidence was still informative, though: the 26% of rows it
was ≥0.9 sure about were 82% right.

**The fix: train on both sources, test on merchants neither has seen.** Their rows are matched to
their generator's own merchant list (88% of rows, 894 merchants) and split by merchant, so every
wrapper of a merchant (`PAYPAL INST XFER PLURALSIGHT`, `WITHDRAWAL FROM PLURALSIGHT`, ...) stays on
one side. Tests check that no merchant crosses the split and that their test rows never reach a
training file ([test_external.py](tests/test_external.py)). Results are on those withheld merchants:

| | their held-out merchants (14,206 rows) | not in our directory (10,277) | my test split (whole merchants held out) |
|---|---|---|---|
| rules baseline | 33.9% | – | 53.5% |
| model-v2 (my data only) | 39.2% | 30.6% | 80.5% ± 0.9 |
| **model-v3 (both sources)** | **75.3%** (F1 0.735) | **71.3%** | **84.4% ± 0.2** |

More varied training data helped on **my** test set too, by 3.9 points. The first-seen merchant
regime gained the most (73.1% → 81.5%).

**A shortcut the sensitivity check caught.** Their data has no amounts, so the first retrain gave
their rows a constant stand-in amount. The model learned "amount −42 means this source": accuracy
moved 12 points when the test stand-in changed. Training rows now get random, label-independent
amounts, and accuracy is flat across stand-ins (75.6% / 75.3% at ×0.25 / ×4).

**The full system on the same withheld merchants.** With the production routing policy unchanged,
unsure rows and merchants outside the directory go to Claude Haiku 5.5, one call per merchant key
([external_hybrid.py](ledgerlens/external_hybrid.py)). On a sample of 1,988 held-out rows with an
equal count per category:

| | accuracy | macro-F1 |
|---|---|---|
| model only | 73.8% | 0.743 |
| **model + Claude Haiku 5.5 fallback** | **90.3%** | **0.910** |

77% of these rows were routed, in 35 requests, for a measured **$0.027** ($0.014 per 1K
transactions). That routing share is far above the production mix because every merchant here is
new, which is the case the fallback exists for. Results: [external_hybrid.md](results/external_hybrid.md).

**Why it misses, and whether to trust its confidence.** I read 60 random misses and sorted each
by cause ([error analysis](results/external_errors.md)). 43% are brand names with no clue in the
text (`MITSUWA`, `CEREBRAL`), which is the fallback's job; 22% are cases where both labels are
defensible (airport parking: Travel or Transportation?), so no model can score 100% here.
Calibration error is 0.053: rows at 0.9+ confidence are right 94.8% of the time, against a stated
0.98, so the model is mildly overconfident and the routing threshold comes from measured accuracy.

Reproduce: `python -m ledgerlens.external_eval --write-training data/synthetic/combined.csv`, then
`python -m ledgerlens.train --data data/synthetic/combined.csv`, then
`python -m ledgerlens.external_eval --heldout`.

## Week 6: scale-out (Redis, Kubernetes, observability)

The API used to keep statements, the LLM cache, rate limits and the spend cap in process memory, so
it could only run as one worker. Week 6 moved all of that state into Redis
([state.py](ledgerlens/state.py)). With no state left in the API, it scales by adding processes or
pods, and losing one costs only the requests it was serving at that moment.

### Small requests skip pandas ([report](results/week6_perf.md))

For requests of up to 16 transactions (the common case for a live card swipe or a page of
history), a pure-Python/NumPy path ([fastpath.py](ledgerlens/fastpath.py)) builds the same features
and calls the LightGBM booster directly. Tests check that its outputs are identical to the pandas
path's.

| request (in-process, one core) | pandas | fast path | speedup at p50 |
|---|---|---|---|
| 1 transaction | 10.42 ms p50 / 16.98 ms p99 | **1.33 ms / 5.47 ms** | **7.8×** |
| 16 transactions, one user | 12.84 ms / 16.08 ms | **3.20 ms / 4.06 ms** | **4.0×** |

### Scaling out on one machine ([report](results/week6_scaling.md), [harness](loadtest/run_scaling.py))

160 simulated users on 16 shared statements browse dashboards, page through feeds, fix merchants
and enrich single transactions, sending requests as fast as the API answers. Any worker may serve
any user, so every request depends on shared state.

| uvicorn workers (one 8-core laptop, Redis + locust on the same machine) | throughput | p50 | p99 | errors |
|---|---|---|---|---|
| 1 | 163 req/s | 890 ms | 1.8 s | 0 / 7,313 |
| 2 | 244 req/s | 580 ms | 1.1 s | 0 / 11,010 |
| 4 | **371 req/s (2.3×)** | 360 ms | 1.1 s | 0 / 16,704 |
| 8 | 318 req/s | 260 ms | 2.7 s | 0 / 14,440 |

Four workers is the most this machine can use, because the load generator and Redis share its
cores. Beyond that, capacity means more machines, which is what the Kubernetes setup provides.

**Kill a worker under load** (SIGKILL, 4 workers): **34 of 13,346 requests failed (0.25%)**, all
in the same second: exactly the requests in flight on the dead worker. The supervisor had a
full set of workers again in 0.4 s, and nothing anyone saved was lost.

### Kubernetes, tested on every push ([workflow](.github/workflows/k8s.yml), [manifests](deploy/))

CI builds both images, boots the docker compose stack and smoke-tests it, then deploys the same
images to a 3-node [kind](https://kind.sigs.k8s.io/) cluster:

- **API Deployment**: 3 replicas spread across nodes; startup, readiness and liveness probes; a
  `preStop` drain so deletes don't drop requests; non-root, read-only filesystem, all capabilities
  dropped (the namespace enforces the `restricted` Pod Security Standard)
- **HPA** (3–10 replicas on CPU, via metrics-server) and a **PodDisruptionBudget** (at most one
  replica down during drains); rolling updates never drop below full capacity
- **Redis** for shared state; **Prometheus** finds API pods through the Kubernetes API (namespace-scoped
  RBAC), so new replicas are scraped automatically; **Grafana** comes with its datasource and
  dashboard already set up
- **Chaos test** ([deploy/chaos.sh](deploy/chaos.sh)): an in-cluster load Job runs through the
  Service while one API pod is deleted normally and another is force-killed. The test asserts
  fewer than 1% failed requests, a healed Deployment, a correction that survived, and Prometheus
  scraping every replica.

Latest CI run ([report](results/k8s_chaos.md)):

| 75 s of in-cluster load, 16 clients, a new connection per request | |
|---|---|
| requests through the Service | 13,938 (186 req/s), p50 56 ms / p99 403 ms |
| failed, across a normal pod delete **and** a force-kill | **0** |
| autoscaling | the HPA took the API from **3 to 8 replicas** under the load (CPU at 341% of request) |
| back to full strength after the force-kill | 10 s |
| correction saved before the chaos, still there after | yes |

```bash
docker compose up --build        # dashboard :3000, Grafana :3001, Prometheus :9090, API :8000
kind create cluster --name ledgerlens --config deploy/kind.yaml
kind load docker-image ledgerlens-api:dev ledgerlens-web:dev --name ledgerlens
kubectl apply -k deploy/ && deploy/chaos.sh
```

### Bugs the load tests caught

- **Corrections bottlenecked on a lock, then failed when a worker died.** Each correction first
  locked the whole statement, decoded and re-encoded it as JSON, and wrote it back. Under load, writers
  queued past the lock's timeout (500s, then retryable 503s on about 6% of corrections at 2 workers). A worker
  SIGKILLed while holding the lock blocked that statement's edits until the lease expired.
  The fix was a different data model, not a tuned timeout. The statement is now written once, and
  corrections live beside it as hash fields. Corrections to different merchants commute, and each
  field is last-writer-wins, so a correction is one O(1) atomic `MULTI` with no lock. Readers rebuild
  the corrected view only when the version changes.
- **The first chaos run killed the wrong process.** uvicorn's children include Python's
  multiprocessing resource tracker, and the harness killed that instead of a worker. That's why
  the run showed "0 failures, not replaced". The harness now identifies workers by command line.
- **The container couldn't read its own model (found by CI).** `fetch_model.py` downloaded into a
  `NamedTemporaryFile`, which is created `0600`, so the non-root API user got `EACCES`. The fix for
  that exposed another: `COPY --chmod=0444` also made the new directory `0444`. With several
  workers the uvicorn parent then exited 0, so Compose reported a clean exit. The image build now
  checks that the service user can read the model.
- **`/v1/enrich` with the LLM fallback skipped the daily spend cap.** Only the statement path
  checked it. Both paths now go through the same budget.

## Labeling real data

This is the number founders will ask about.

1. Export CSVs from your bank(s): SoFi, Chase, BofA, Amex and Apple Card all offer CSV export.
2. Run `.venv/bin/python scripts/label.py ~/Downloads/*.csv`. Columns are auto-detected and descriptions are
   deduped. Each row gets a suggested merchant and category: press Enter to accept, `1-18` to change the category,
   `m` to edit the merchant, `s` to skip, `u` to undo, `?` for help, `q` to save and quit. You can resume anytime.
3. Aim for **1–2K unique descriptions**. Then run `.venv/bin/python -m ledgerlens.evaluate --real data/real/labeled.csv`,
   which reports the rules baseline and the trained model side by side. Rows are unique descriptions, so this is the
   first-seen regime (expect it to look like the 81.5% first-seen row, not the 84.4% one).

`data/real/` is gitignored, so your bank data stays on your machine.

## Roadmap

- [x] **Week 1**: synthetic generator, normalizer, rules baseline, eval harness, labeling tool
- [x] **Week 2**: merchant resolver, stacked TF-IDF + LightGBM category model, ablations, leakage audit
- [x] **Week 3**: FastAPI serving, locust load test, confidence routing, LLM fallback (measured on Haiku 5.5), cost per 1M transactions
  - [x] route "merchant not in directory" rows to the LLM too, with a per-merchant cache (merchant accuracy 52.8% → 82.2%)
- [x] **Week 4**: Next.js dashboard + Claude tool-calling finance agent with eval set
- [x] **Week 5**: Render blueprint + CI, public-demo guards, verified model download, [writeup](docs/WRITEUP.md), [demo script](docs/DEMO.md)
- [x] Unseen-bank-format evaluation + label-free boilerplate learner ([results](results/week5_formats.md))
- [x] Boilerplate learner on in production for merchant names (category unaffected by design; see the gate above)
- [x] User corrections: fix once, applied to every transaction from that merchant; review list; measured lift ([results](results/week5_corrections.md))
- [x] **Week 6**: pandas-free fast path, Redis shared state, Prometheus/Grafana, Docker, Kubernetes with a chaos test in CI
- [x] Error analysis + calibration on the independent benchmark; [model card](docs/MODEL_CARD.md); ruff + 85% coverage gate in CI
- [ ] Hand-labeled real-data eval (`scripts/label.py`) and re-run of the LLM fallback eval on the fixed model
