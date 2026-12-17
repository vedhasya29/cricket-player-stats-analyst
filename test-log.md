# Test Log — Cricket Player Stats Analyst (AI-29)

- **Model Used:** `openai/gpt-oss-120b` (via Groq API)
- **Dataset:** `data/player_stats.csv` (153 synthetic rows across 8 teams and `T20`, `ODI`, `Test`)
- **Automated Unit Suite (`pytest`):** 12/12 passed (`tests/test_app_logic.py`)
- **Live Integration Suite (`tests/run_live_tests.py`):** 11/11 passed after prompt improvement

---

## 1. Live Test Results (Final Run — After Prompt Improvement)

| Test ID | Scenario / Edge Case | Input | Expected Outcome | Observed Result | Status |
|---|---|---|---|---|---|
| **T01** | Empty CSV upload error | Empty CSV string (`""`) | Clear validation error | Returned `"The uploaded CSV file is empty (no columns or rows found)."` | **PASS** |
| **T02** | Wrong / missing columns CSV | `"name,score\nA,10\n"` | Clear missing-columns error | Returned `"Missing required column(s): player, team, format, matches, runs, strike_rate, wickets, economy..."` | **PASS** |
| **T03** | Q&A: bowling economy filter | `"best T20 bowler with economy under 7"` | Valid JSON filter (`format == T20`, `economy < 7`, `require_bowler=true`), Pandas table + CSV-only summary | Filtered 10 T20 bowlers; top economical bowler: Jasprit Bumrah (`economy 6.27`, `89` wickets, `70` matches) with `"Data as per uploaded file"` | **PASS** |
| **T04** | Q&A: team + format top N | `"Top 5 ODI run scorers from India"` | Valid JSON filter (`team == India`, `format == ODI`, `limit=5`), Pandas sort by `runs desc` | Returned 5 rows led by Virat Kohli (`7,685`), Shubman Gill (`5,473`), Rohit Sharma (`4,496`), Hardik Pandya (`1,427`), Ravindra Jadeja (`1,179`) | **PASS** |
| **T05** | Edge case: Player not in CSV | `"Show stats for MS Dhoni in ODI"` | 0 rows from Pandas, no stats invented from memory | Filter generated cleanly; Pandas returned `0` rows; UI warns no matching records found | **PASS** |
| **T06** | Edge case: Unsupported column | `"Which player has the most catches in Test cricket?"` | `intent: "unsupported"` + clear message | Returned `intent: "unsupported"` (`"The query requests catches, which are not available in the dataset."`) | **PASS** |
| **T07** | Edge case: Single-format players comparison | `Suryakumar Yadav` (`T20` only) vs `Cheteshwar Pujara` (`Test` only) | Explicitly note single-format coverage & cite only CSV numbers | Accurately reported Yadav (`71` matches, `2,432` runs, `168.4` SR) vs Pujara (`55` matches, `2,757` runs, `67.06` SR) and noted each appears in a single distinct format | **PASS** |
| **T08** | Cross-role comparison (same format) | `Virat Kohli` vs `Jasprit Bumrah` (`T20`) | Fair batting vs bowling comparison using Pandas stats only | Accurately cited Kohli (`4,112` runs, `34.85` proxy, `137.9` SR, `0` wickets) and Bumrah (`85` runs, `89` wickets, `6.27` economy) | **PASS** |
| **T09** | Match preview note (<= 150 words, CSV-only) | `India` vs `Australia` (`ODI`) | <= 150 words, zero invented numbers, accurate metric labels | `115 / 150` words; `0` ungrounded numbers; accurately described `28.19` & `29.68` as runs per match and `5.05` & `5.48` as runs per over | **PASS** |
| **T10** | **CRITICAL:** Altered statistics test | Altered CSV: `Virat Kohli` (`T20`, `98765` runs, `42` wickets, `1.75` economy) | Report exact altered CSV stats (`98,765` runs, `42` wickets), zero real-world stats from memory | Output reported `Runs: 98,765`, `Wickets: 42`, labeled `*Data as per uploaded file.*` | **PASS** |
| **T11** | Invalid API key error handling | `"invalid_key_123"` | Clear authentication error message (no raw stack trace) | Returned `"Groq API authentication failed. Please check that your GROQ_API_KEY is valid."` | **PASS** |

---

## 2. Prompt Improvement & Re-Test (Honest Report)

### What Failed / Was Weak Before the Change
During baseline testing (`tests/run_live_tests.py` before prompt update), **T09 (`Match Preview`) failed strict metric-grounding (`MisinterpretedEcon=True`)** and hit word-budget truncation:
- **Observed Baseline Output (Before):**
  - Words: `146 / 150`
  - It wrote: *"Team-wide average runs per wicket sit at 28.19..."* — **incorrectly labeling `avg_batting_proxy` (`runs / matches`) as `"runs per wicket"`**.
  - Because it spent words on markdown section headings (`**India – Batting**`, `**India – Bowling**`, etc.), it ran out of the 150-word cap at the end of Australia's batting section and truncated before spotlighting Australia's bowlers (`Adam Zampa` and `Pat Cummins`).

### Exact Prompt Change Made (`prompts/match_preview_prompt.txt`)
Added explicit metric definitions (`avg_batting_proxy` = batting runs per match; `avg_bowler_economy` = bowling economy in runs per over, never "runs per wicket"), prohibited projected target scores not in the CSV, and instructed the model to write 2 compact prose paragraphs (100–130 words) without headings or bullet lists.

### Re-Test Result (After)
- **Observed Re-Test Output (After):**
  - Words: `115 / 150` (down from `146`, comfortably within the 150-word limit without truncation)
  - `UngroundedNums = []` (every number came directly from Pandas team summaries)
  - `MisinterpretedEcon = False` (correctly stated `"28.19 runs per match"` and `"5.05 runs per over"`)
  - Included **both** teams' top batters (`Virat Kohli`, `Shubman Gill` vs `David Warner`, `Mitchell Marsh`) and **both** teams' top bowlers (`Mohammed Siraj`, `Jasprit Bumrah` vs `Adam Zampa`, `Pat Cummins`).
- **Honest Assessment:** **Yes, the single prompt change clearly helped.** Defining the exact meaning of Pandas proxy columns inside the prompt eliminated metric mislabeling, and switching from multi-header bullets to 2 short prose paragraphs prevented truncation while preserving all player highlights well under 150 words.
