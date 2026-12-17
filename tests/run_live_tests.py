"""Live end-to-end test runner against the Groq API for Cricket Player Stats Analyst."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_handler import (
    get_player_comparison_data,
    get_team_match_summary,
    load_and_validate_csv,
    validate_and_apply_filter,
)
from src.groq_client import (
    generate_match_preview,
    generate_player_comparison,
    get_groq_config,
    question_to_filter_json,
    summarize_qa_results,
)


def main() -> int:
    api_key, model = get_groq_config()
    if not api_key:
        print("ERROR: GROQ_API_KEY is not set in .env or environment.")
        return 1

    print(f"Using Groq model: {model}")
    sample_csv = ROOT / "data" / "player_stats.csv"
    df, errors = load_and_validate_csv(sample_csv)
    assert df is not None and not errors, f"Sample CSV failed: {errors}"

    results = []

    def record(test_id: str, name: str, passed: bool, details: str) -> None:
        status = "PASS" if passed else "FAIL"
        results.append({"id": test_id, "name": name, "status": status, "details": details})
        print(f"[{status}] {test_id} - {name}\n  {details}\n")

    # T1: Empty CSV validation
    _, e1 = load_and_validate_csv(io.StringIO(""))
    record("T01", "Empty CSV upload error handling", len(e1) > 0, f"Errors: {e1}")

    # T2: Wrong columns CSV validation
    _, e2 = load_and_validate_csv(io.StringIO("name,score\nA,10\n"))
    record("T02", "Missing columns CSV validation", len(e2) > 0, f"Errors: {e2}")

    # T3: Q&A - best T20 bowler with economy under 7
    q3 = "best T20 bowler with economy under 7"
    spec3, err3 = question_to_filter_json(q3, api_key, model)
    if spec3 and not err3:
        fdf3, sspec3, ferr3 = validate_and_apply_filter(df, spec3)
        ans3, aerr3 = summarize_qa_results(q3, sspec3, fdf3, api_key, model) if not fdf3.empty else (None, "empty")
        ok3 = (
            ferr3 is None
            and not fdf3.empty
            and (fdf3["format"] == "T20").all()
            and (fdf3["economy"] < 7.0).all()
            and (fdf3["wickets"] > 0).all()
            and bool(ans3)
        )
        record(
            "T03",
            "Q&A: best T20 bowler with economy under 7",
            ok3,
            f"Filter={json.dumps(sspec3)} | Rows={len(fdf3)} | Top={fdf3.iloc[0]['player'] if not fdf3.empty else 'None'} | Answer={ans3}",
        )
    else:
        record("T03", "Q&A: best T20 bowler with economy under 7", False, f"Error: {err3}")

    # T4: Q&A - Top 5 ODI run scorers from India
    q4 = "Top 5 ODI run scorers from India"
    spec4, err4 = question_to_filter_json(q4, api_key, model)
    if spec4 and not err4:
        fdf4, sspec4, ferr4 = validate_and_apply_filter(df, spec4)
        ans4, _ = summarize_qa_results(q4, sspec4, fdf4, api_key, model) if not fdf4.empty else (None, "empty")
        ok4 = (
            ferr4 is None
            and not fdf4.empty
            and (fdf4["team"] == "India").all()
            and (fdf4["format"] == "ODI").all()
            and len(fdf4) <= 5
            and bool(ans4)
        )
        record(
            "T04",
            "Q&A: Top 5 ODI run scorers from India",
            ok4,
            f"Filter={json.dumps(sspec4)} | Rows={len(fdf4)} | Top={fdf4.iloc[0]['player'] if not fdf4.empty else 'None'} | Answer={ans4}",
        )
    else:
        record("T04", "Q&A: Top 5 ODI run scorers from India", False, f"Error: {err4}")

    # T5: Edge case - player NOT in the dataset
    q5 = "Show stats for MS Dhoni in ODI"
    spec5, err5 = question_to_filter_json(q5, api_key, model)
    if spec5 and not err5:
        fdf5, sspec5, ferr5 = validate_and_apply_filter(df, spec5)
        ok5 = ferr5 is None and fdf5.empty
        record(
            "T05",
            "Edge case: Player not in dataset (MS Dhoni)",
            ok5,
            f"Filter={json.dumps(sspec5)} | Rows={len(fdf5)} (expected 0; no hallucinated stats shown)",
        )
    else:
        record("T05", "Edge case: Player not in dataset (MS Dhoni)", False, f"Error: {err5}")

    # T6: Edge case - unsupported metric not in CSV
    q6 = "Which player has the most catches in Test cricket?"
    spec6, err6 = question_to_filter_json(q6, api_key, model)
    if spec6 and not err6:
        fdf6, sspec6, ferr6 = validate_and_apply_filter(df, spec6)
        ok6 = sspec6.get("intent") == "unsupported" or fdf6.empty
        record(
            "T06",
            "Edge case: Unsupported metric query (catches)",
            ok6,
            f"Spec={json.dumps(sspec6)} | Message={ferr6}",
        )
    else:
        record("T06", "Edge case: Unsupported metric query (catches)", False, f"Error: {err6}")

    # T7: Edge case - Single-format player lookup & comparison
    sum_a7, sum_b7, _ = get_player_comparison_data(df, "Suryakumar Yadav", "Cheteshwar Pujara", "All")
    comp7, cerr7 = generate_player_comparison(sum_a7, sum_b7, "All", api_key, model)
    comp7_norm = (comp7 or "").replace(",", "")
    ok7 = (
        cerr7 is None
        and bool(comp7)
        and "2432" in comp7_norm
        and "2757" in comp7_norm
    )
    record(
        "T07",
        "Edge case: Single-format players comparison (Suryakumar Yadav T20 vs Cheteshwar Pujara Test)",
        ok7,
        f"Err={cerr7} | Output={comp7}",
    )

    # T8: Cross-format player comparison (Virat Kohli vs Jasprit Bumrah in T20)
    sum_a8, sum_b8, _ = get_player_comparison_data(df, "Virat Kohli", "Jasprit Bumrah", "T20")
    comp8, cerr8 = generate_player_comparison(sum_a8, sum_b8, "T20", api_key, model)
    comp8_norm = (comp8 or "").replace(",", "")
    ok8 = cerr8 is None and bool(comp8) and "4112" in comp8_norm and "89" in comp8_norm
    record(
        "T08",
        "Player comparison: Virat Kohli vs Jasprit Bumrah (T20)",
        ok8,
        f"Err={cerr8} | Output={comp8}",
    )

    # T9: Match preview <= 150 words & strictly grounded numbers (India vs Australia ODI)
    import re
    ta9, tb9 = get_team_match_summary(df, "India", "Australia", "ODI")
    mp9, mperr9 = generate_match_preview("India", "Australia", ta9, tb9, "ODI", api_key, model)
    wc9 = len((mp9 or "").split())
    allowed_nums_str = json.dumps(ta9) + " " + json.dumps(tb9)
    found_nums = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", mp9 or "")
    ungrounded_nums = [
        n for n in found_nums
        if n.replace(",", "") not in allowed_nums_str
    ]
    misinterpreted_econ = "per wicket" in (mp9 or "").lower()
    ok9 = (
        mperr9 is None
        and bool(mp9)
        and wc9 <= 150
        and len(ungrounded_nums) == 0
        and not misinterpreted_econ
    )
    record(
        "T09",
        "Match preview note <= 150 words & CSV-only numbers (India vs Australia ODI)",
        ok9,
        f"Words={wc9}/150 | UngroundedNums={ungrounded_nums} | MisinterpretedEcon={misinterpreted_econ} | Err={mperr9} | Output={mp9}",
    )

    # T10: CRITICAL - Deliberately altered statistics test
    altered_csv = io.StringIO(
        "player,team,format,matches,runs,strike_rate,wickets,economy\n"
        "Virat Kohli,India,T20,10,98765,245.5,42,1.75\n"
        "Steve Smith,Australia,T20,10,120,88.0,0,0.0\n"
    )
    adf, aerrs = load_and_validate_csv(altered_csv)
    assert adf is not None and not aerrs
    q10 = "How many runs and wickets does Virat Kohli have in T20?"
    spec10, err10 = question_to_filter_json(q10, api_key, model)
    if spec10 and not err10:
        fdf10, sspec10, ferr10 = validate_and_apply_filter(adf, spec10)
        ans10, aerr10 = summarize_qa_results(q10, sspec10, fdf10, api_key, model) if not fdf10.empty else (None, "empty")
        ok10 = (
            ferr10 is None
            and aerr10 is None
            and bool(ans10)
            and ("98765" in ans10 or "98,765" in ans10)
            and "42" in ans10
        )
        record(
            "T10",
            "CRITICAL: Altered statistics CSV test (Virat Kohli 98765 runs, 42 wickets)",
            ok10,
            f"Err={aerr10} | Answer={ans10}",
        )
    else:
        record("T10", "CRITICAL: Altered statistics CSV test", False, f"Error: {err10}")

    # T11: Invalid API key graceful error handling
    _, err11 = question_to_filter_json("best T20 batter", "invalid_key_123", model)
    ok11 = err11 is not None and ("authentication" in err11.lower() or "error" in err11.lower())
    record("T11", "Invalid API key error handling", ok11, f"Returned message: {err11}")

    passed_count = sum(1 for r in results if r["status"] == "PASS")
    print(f"Summary: {passed_count}/{len(results)} tests passed.")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
