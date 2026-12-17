"""Deterministic unit and edge-case tests for Cricket Player Stats Analyst."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.charts import (
    build_format_batting_chart,
    build_format_bowling_chart,
    build_player_comparison_bar,
    build_player_comparison_radar,
)
from src.data_handler import (
    get_dataset_kpis,
    get_format_leaderboards,
    get_player_comparison_data,
    get_team_match_summary,
    load_and_validate_csv,
    validate_and_apply_filter,
)
from src.groq_client import _extract_json_object, enforce_word_limit

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "player_stats.csv"


def test_sample_csv_has_at_least_100_rows_and_valid_schema():
    df, errors = load_and_validate_csv(SAMPLE_CSV)
    assert errors == []
    assert df is not None
    assert len(df) >= 100
    assert "batting_avg_proxy" in df.columns
    assert "bat_rank" in df.columns
    assert "bowl_rank" in df.columns


def test_empty_csv_shows_clear_error():
    empty_buf = io.StringIO("")
    df, errors = load_and_validate_csv(empty_buf)
    assert df is None
    assert len(errors) == 1
    assert "empty" in errors[0].lower()


def test_missing_columns_shows_clear_error():
    bad_buf = io.StringIO("player,team,runs\nVirat Kohli,India,1000\n")
    df, errors = load_and_validate_csv(bad_buf)
    assert df is None
    assert "Missing required column" in errors[0]


def test_invalid_format_value_rejected():
    bad_fmt = io.StringIO(
        "player,team,format,matches,runs,strike_rate,wickets,economy\n"
        "Test Player,India,T10,10,300,150.0,0,0.0\n"
    )
    df, errors = load_and_validate_csv(bad_fmt)
    assert df is None
    assert "Invalid value(s) in 'format'" in errors[0]


def test_batting_avg_proxy_and_format_rankings():
    df, errors = load_and_validate_csv(SAMPLE_CSV)
    assert errors == []
    assert df is not None

    row = df[(df["player"] == "Virat Kohli") & (df["format"] == "T20")].iloc[0]
    expected_proxy = round(row["runs"] / row["matches"], 2)
    assert row["batting_avg_proxy"] == expected_proxy

    bat_t20, bowl_t20 = get_format_leaderboards(df, "T20", top_n=5)
    assert len(bat_t20) == 5
    assert bat_t20["runs"].is_monotonic_decreasing
    assert (bowl_t20["wickets"] > 0).all()
    assert (bowl_t20["economy"] > 0).all()


def test_filter_t20_bowler_economy_under_7():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None

    spec = {
        "intent": "filter",
        "filters": [
            {"column": "format", "op": "==", "value": "T20"},
            {"column": "economy", "op": "<", "value": 7},
        ],
        "require_bowler": True,
        "sort_by": "wickets",
        "sort_order": "desc",
        "limit": 5,
        "reason": "Top T20 bowlers with economy under 7",
    }
    res, sanitized, err = validate_and_apply_filter(df, spec)
    assert err is None
    assert not res.empty
    assert (res["format"] == "T20").all()
    assert (res["economy"] < 7.0).all()
    assert (res["wickets"] > 0).all()
    assert sanitized["limit"] == 5


def test_missing_player_returns_empty_dataframe():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None

    spec = {
        "intent": "player_lookup",
        "filters": [{"column": "player", "op": "contains", "value": "MS Dhoni"}],
        "require_bowler": False,
        "sort_by": "runs",
        "sort_order": "desc",
        "limit": 10,
        "reason": "Lookup player MS Dhoni",
    }
    res, _, err = validate_and_apply_filter(df, spec)
    assert err is None
    assert res.empty


def test_single_format_player_comparison_edge_case():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None

    # Suryakumar Yadav appears only in T20; Cheteshwar Pujara appears only in Test
    sum_a, sum_b, comp_df = get_player_comparison_data(
        df, "Suryakumar Yadav", "Cheteshwar Pujara", format_scope="T20"
    )
    assert sum_a["single_format_only"] is True
    assert sum_a["available_formats_in_csv"] == ["T20"]
    assert sum_a["has_data_in_selected_format"] is True

    assert sum_b["single_format_only"] is True
    assert sum_b["available_formats_in_csv"] == ["Test"]
    assert sum_b["has_data_in_selected_format"] is False
    assert sum_b["runs"] == 0
    assert len(comp_df) == 6

    radar = build_player_comparison_radar(sum_a, sum_b)
    bar = build_player_comparison_bar(sum_a, sum_b)
    assert len(radar.data) == 2
    assert len(bar.data) == 2


def test_altered_statistics_csv_propagation():
    altered_csv = io.StringIO(
        "player,team,format,matches,runs,strike_rate,wickets,economy\n"
        "Virat Kohli,India,T20,10,99999,299.5,55,1.25\n"
        "Steve Smith,Australia,T20,10,50,75.0,0,0.0\n"
    )
    df, errors = load_and_validate_csv(altered_csv)
    assert errors == []
    assert df is not None
    kpis = get_dataset_kpis(df)
    assert kpis["total_runs"] == 100049
    team_a, team_b = get_team_match_summary(df, "India", "Australia", "T20")
    assert team_a["total_runs"] == 99999
    assert team_a["top_bowlers"][0]["economy"] == 1.25


def test_invalid_filter_column_rejected():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None
    _, _, err = validate_and_apply_filter(
        df,
        {"intent": "filter", "filters": [{"column": "centuries", "op": ">", "value": 10}]},
    )
    assert err is not None
    assert "Invalid filter column" in err


def test_word_limit_and_json_extraction():
    long_text = " ".join([f"word{i}" for i in range(180)]) + "."
    capped = enforce_word_limit(long_text, max_words=150)
    assert len(capped.split()) <= 150

    parsed = _extract_json_object('```json\n{"intent": "filter", "filters": []}\n```')
    assert parsed["intent"] == "filter"


def test_leaderboard_charts_build():
    df, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None
    bat, bowl = get_format_leaderboards(df, "ODI", top_n=5)
    assert len(build_format_batting_chart(bat, "ODI").data) == 1
    assert len(build_format_bowling_chart(bowl, "ODI").data) == 1
