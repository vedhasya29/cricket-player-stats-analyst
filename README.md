# 🏏 Cricket Player Stats Analyst (AI-29)

A stat-backed cricket analytics dashboard built with **Python, Streamlit, Pandas, Plotly, and the Groq API**. Upload a cricket statistics CSV (or explore the bundled synthetic sample dataset) to browse format-wise leaderboards, ask plain-English questions translated into validated Pandas filters, compare any two players with interactive charts, and generate grounded match-preview notes within 150 words.

> **Live App Link:** *Pending Streamlit Community Cloud deployment (see Deployment section below).*

---

## 1. Problem Statement & Dataset Source

### Problem
Cricket fans and analysts often want quick answers to natural-language questions (e.g., *"best T20 bowler with economy under 7"*), head-to-head player comparisons, and concise match previews—without risking AI hallucinations or memorized career statistics that contradict the dataset at hand.

### Dataset Source (`data/player_stats.csv`)
- **Source:** 100% **synthetic dataset** generated specifically for this project (`153` rows across `8` international teams and `3` formats: `T20`, `ODI`, `Test`).
- **Required Columns:** `player`, `team`, `format`, `matches`, `runs`, `strike_rate`, `wickets`, `economy`.
- **Edge Cases Included:** Players who appear in **only one format** (e.g., `Suryakumar Yadav` in `T20`, `Cheteshwar Pujara` in `Test`, `Fakhar Zaman` in `ODI`) alongside multi-format players, pure batters (`wickets = 0`, `economy = 0.0`), all-rounders, and specialist bowlers.

---

## 2. AI Workflow & Prompts

All arithmetic, aggregations, proxies (`batting_avg_proxy = runs / matches`, `wickets_per_match = wickets / matches`), rankings (`bat_rank`, `bowl_rank` via Pandas `groupby("format")`), and filtering execute **strictly in Pandas**—never in the LLM.

1. **Natural Language Q&A (`prompts/filter_prompt.txt` -> Pandas -> `prompts/qa_summary_prompt.txt`)**
   - Groq translates the plain-English question into a strict JSON filter schema (`intent`, `filters`, `require_bowler`, `sort_by`, `sort_order`, `limit`).
   - Python validates column names, operators (`==`, `!=`, `<`, `<=`, `>`, `>=`, `contains`), and data types before running the filter in Pandas.
   - Only the matching Pandas rows (capped at 15 rows and required columns) are sent to Groq to write a concise summary labeled **`Data as per uploaded file`**.
2. **Player Comparison (`prompts/comparison_prompt.txt`)**
   - Pandas computes side-by-side totals, averages, and format availability for the two selected players (flagging single-format players).
   - Only those two player summaries are sent to Groq alongside interactive Plotly **Radar** and **Grouped Bar** charts.
3. **Match Preview Note (`prompts/match_preview_prompt.txt`)**
   - Pandas aggregates each team's runs, batting average proxy, strike rate, wickets, bowler economy, and top 2 batters/bowlers.
   - Groq writes a concise preview note strictly **<= 150 words**, verified by a Python word-limit guard (`enforce_word_limit`).

---

## 3. Model Name Used

- **Groq Model:** `openai/gpt-oss-120b` (with `reasoning_effort="low"` so reasoning tokens do not exhaust the completion budget).
- *Note:* The model ID is configurable via `GROQ_MODEL` in `.env` or Streamlit Secrets. During setup, we queried Groq's live `/models` endpoint on the active account and selected `openai/gpt-oss-120b` as the active production text model.

---

## 4. Test Results Summary (Pass / Fail)

- **Unit & Validation Suite (`pytest tests/test_app_logic.py`):** **12 / 12 PASSED**
- **Live End-to-End Groq Suite (`tests/run_live_tests.py`):** **11 / 11 PASSED** (full details in [test-log.md](test-log.md))

| Category | Tests Covered | Result |
|---|---|---|
| CSV Validation | Empty CSV, missing columns, invalid `format` values | **PASS** |
| Pandas Metrics & Filters | `batting_avg_proxy`, format rankings, `T20` bowler `economy < 7`, top 5 India `ODI` runs | **PASS** |
| Edge Cases | Single-format player comparison (`Suryakumar Yadav` vs `Cheteshwar Pujara`), missing player (`MS Dhoni`), unsupported column (`catches`) | **PASS** |
| **Critical Altered-Stats Test** | Deliberately altered CSV (`Virat Kohli`: `98,765` runs, `42` wickets in `T20`) — AI reported exact altered CSV values only | **PASS** |
| Match Preview & Error Handling | `India vs Australia (ODI)` preview (`115/150` words, 0 ungrounded numbers), invalid API key error handling | **PASS** |

---

## 5. Prompt Improvement & Re-Test

- **Issue Observed Before Change:** In baseline live test `T09`, `prompts/match_preview_prompt.txt` caused the model to mislabel `avg_batting_proxy` (`28.19` runs per match) as *"average runs per wicket"* and spend words on section headings, leading to truncation at `146` words before covering Australia's bowlers.
- **Change Made:** Updated `prompts/match_preview_prompt.txt` with explicit metric definitions (`avg_batting_proxy` = batting runs per match; `avg_bowler_economy` = runs per over), banned projected target scores, and instructed a compact 2-paragraph format (`100-130` words).
- **Re-Test Outcome:** Re-running `T09` produced a complete **`115`-word** match preview with **0 ungrounded numbers**, accurate metric descriptions (`"runs per match"` and `"runs per over"`), and full coverage of both teams' top batters and bowlers.

---

## 6. Responsible AI Checks

- **CSV-Only Grounding:** Every AI answer displays a **`Data as per uploaded file`** badge and passed the deliberately altered-statistics test (`98,765` runs / `42` wickets) with zero memorized real-world stats leaked.
- **No Whole-CSV Prompting:** Only compact Pandas summaries or filtered rows (max 15 rows) are ever sent to Groq.
- **No Personal Remarks / Confidential Data:** Prompts restrict commentary strictly to sporting performance metrics; the bundled CSV is entirely synthetic.
- **Secret Hygiene:** `GROQ_API_KEY` is read exclusively from `.env` or `st.secrets`; `.env` and `.streamlit/secrets.toml` are excluded via `.gitignore`.

---

## 7. Local Setup & Running the App

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt

# 2. Configure your Groq API key locally
copy .env.example .env
# Edit .env and set GROQ_API_KEY=your_real_key

# 3. Launch Streamlit
streamlit run app.py
```

## 8. Streamlit Community Cloud Deployment

1. Push this repository (without `.env`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, branch, and main file `app.py`.
3. Under **Advanced settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
4. Click **Deploy**.
