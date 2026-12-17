"""CSV loading, validation, Pandas feature engineering, filtering, and aggregation."""

from __future__ import annotations

from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "player",
    "team",
    "format",
    "matches",
    "runs",
    "strike_rate",
    "wickets",
    "economy",
]

NUMERIC_COLUMNS = ["matches", "runs", "strike_rate", "wickets", "economy"]
VALID_FORMATS = {"T20", "ODI", "Test"}

ALLOWED_FILTER_COLUMNS = set(REQUIRED_COLUMNS) | {"batting_avg_proxy", "wickets_per_match"}
ALLOWED_OPERATORS = {"==", "!=", "<", "<=", ">", ">=", "contains"}
ALLOWED_SORT_COLUMNS = {"matches", "runs", "strike_rate", "wickets", "economy", "batting_avg_proxy", "wickets_per_match"}


def load_and_validate_csv(source: Any) -> tuple[pd.DataFrame | None, list[str]]:
    """Load a CSV file/buffer, validate schema and values, and compute Pandas metrics.

    Returns (enriched_df, errors). If errors is non-empty, enriched_df is None.
    """
    errors: list[str] = []

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return None, ["The uploaded CSV file is empty (no columns or rows found)."]
    except pd.errors.ParserError as exc:
        return None, [f"The file could not be parsed as valid CSV: {exc}"]
    except Exception as exc:
        return None, [f"Unable to read CSV file: {exc}"]

    if df.empty:
        return None, ["The uploaded CSV contains headers but has 0 data rows."]

    # Normalize column whitespace while checking exact required names
    df.columns = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return None, [
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        ]

    # Work on clean copy of required columns (preserving order)
    df = df[REQUIRED_COLUMNS].copy()

    # Strip strings in text columns
    for col in ["player", "team", "format"]:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            errors.append(f"Column '{col}' contains empty or missing values.")
        else:
            df[col] = df[col].astype(str).str.strip()

    if not errors:
        invalid_formats = sorted(set(df["format"]) - VALID_FORMATS)
        if invalid_formats:
            errors.append(
                f"Invalid value(s) in 'format': {', '.join(invalid_formats)}. "
                f"Allowed values are: T20, ODI, Test."
            )

    # Validate numeric columns
    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            errors.append(f"Column '{col}' must contain only valid numbers.")
        elif (converted < 0).any():
            errors.append(f"Column '{col}' cannot contain negative numbers.")
        else:
            df[col] = converted

    if not errors and (df["matches"] <= 0).any():
        errors.append("Column 'matches' must be greater than 0 for every row.")

    if errors:
        return None, errors

    df["matches"] = df["matches"].astype(int)
    df["runs"] = df["runs"].astype(int)
    df["wickets"] = df["wickets"].astype(int)
    df["strike_rate"] = df["strike_rate"].astype(float).round(2)
    df["economy"] = df["economy"].astype(float).round(2)

    # Pandas-computed proxies and format-wise rankings
    df["batting_avg_proxy"] = (df["runs"] / df["matches"]).round(2)
    df["wickets_per_match"] = (df["wickets"] / df["matches"]).round(2)

    df["bat_rank"] = (
        df.groupby("format")["runs"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # For bowling rank: rank bowlers (wickets > 0) within each format; non-bowlers get NA
    df["bowl_rank"] = pd.NA
    bowler_mask = df["wickets"] > 0
    if bowler_mask.any():
        df.loc[bowler_mask, "bowl_rank"] = (
            df.loc[bowler_mask]
            .groupby("format")["wickets"]
            .rank(method="min", ascending=False)
            .astype(int)
        )

    return df, []


def get_dataset_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level KPI metrics purely with Pandas."""
    return {
        "total_rows": int(len(df)),
        "unique_players": int(df["player"].nunique()),
        "unique_teams": int(df["team"].nunique()),
        "formats_present": sorted(df["format"].unique().tolist()),
        "total_runs": int(df["runs"].sum()),
        "total_wickets": int(df["wickets"].sum()),
    }


def get_format_leaderboards(
    df: pd.DataFrame, fmt: str, top_n: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top batters and top bowlers for a given format using Pandas."""
    fmt_df = df[df["format"] == fmt].copy()

    bat_board = (
        fmt_df.sort_values(by=["runs", "batting_avg_proxy", "strike_rate"], ascending=[False, False, False])
        .head(top_n)
        [["bat_rank", "player", "team", "matches", "runs", "batting_avg_proxy", "strike_rate"]]
        .reset_index(drop=True)
    )

    bowl_candidates = fmt_df[(fmt_df["wickets"] > 0) & (fmt_df["economy"] > 0)].copy()
    bowl_board = (
        bowl_candidates.sort_values(by=["wickets", "economy", "wickets_per_match"], ascending=[False, True, False])
        .head(top_n)
        [["bowl_rank", "player", "team", "matches", "wickets", "economy", "wickets_per_match"]]
        .reset_index(drop=True)
    )

    return bat_board, bowl_board


def validate_and_apply_filter(
    df: pd.DataFrame, raw_spec: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any], str | None]:
    """Validate LLM-generated filter JSON and execute filtering strictly in Pandas.

    Returns (filtered_df, sanitized_spec, error_message).
    """
    if not isinstance(raw_spec, dict):
        return pd.DataFrame(), {}, "AI returned an invalid filter structure (expected a JSON object)."

    intent = str(raw_spec.get("intent", "filter")).strip()
    reason = str(raw_spec.get("reason", "")).strip()

    if intent == "unsupported":
        msg = reason or "This question asks for metrics not available in the uploaded CSV columns."
        return pd.DataFrame(), {"intent": "unsupported", "filters": [], "reason": msg}, msg

    filters = raw_spec.get("filters", [])
    if not isinstance(filters, list):
        return pd.DataFrame(), {}, "AI returned an invalid 'filters' field (expected a list)."

    sanitized_filters: list[dict[str, Any]] = []
    result = df.copy()

    for f in filters:
        if not isinstance(f, dict):
            return pd.DataFrame(), {}, "Each filter item must be a JSON object."

        col = f.get("column")
        op = f.get("op")
        val = f.get("value")

        if col not in ALLOWED_FILTER_COLUMNS:
            return pd.DataFrame(), {}, f"Invalid filter column '{col}' generated by AI."
        if op not in ALLOWED_OPERATORS:
            return pd.DataFrame(), {}, f"Invalid filter operator '{op}' generated by AI."
        if val is None or val == "":
            continue

        is_numeric_col = col in (set(NUMERIC_COLUMNS) | {"batting_avg_proxy", "wickets_per_match"})

        if is_numeric_col:
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                return pd.DataFrame(), {}, f"Filter value '{val}' is not numeric for column '{col}'."
            if op == "contains":
                return pd.DataFrame(), {}, f"Operator 'contains' cannot be used on numeric column '{col}'."

            if op == "==":
                result = result[result[col] == num_val]
            elif op == "!=":
                result = result[result[col] != num_val]
            elif op == "<":
                result = result[result[col] < num_val]
            elif op == "<=":
                result = result[result[col] <= num_val]
            elif op == ">":
                result = result[result[col] > num_val]
            elif op == ">=":
                result = result[result[col] >= num_val]
            sanitized_filters.append({"column": col, "op": op, "value": num_val})
        else:
            str_val = str(val).strip()
            series_lower = result[col].astype(str).str.lower()
            val_lower = str_val.lower()

            if op == "==":
                result = result[series_lower == val_lower]
            elif op == "!=":
                result = result[series_lower != val_lower]
            elif op == "contains":
                result = result[series_lower.str.contains(val_lower, regex=False, na=False)]
            else:
                return pd.DataFrame(), {}, f"Operator '{op}' is not supported for text column '{col}'."
            sanitized_filters.append({"column": col, "op": op, "value": str_val})

    require_bowler = bool(raw_spec.get("require_bowler", False))
    if require_bowler:
        result = result[(result["wickets"] > 0) & (result["economy"] > 0)]

    sort_by = raw_spec.get("sort_by")
    if sort_by is not None and sort_by != "":
        if sort_by not in ALLOWED_SORT_COLUMNS:
            return pd.DataFrame(), {}, f"Invalid sort column '{sort_by}' generated by AI."
        sort_order = str(raw_spec.get("sort_order", "desc")).lower()
        ascending = sort_order == "asc"
        result = result.sort_values(by=sort_by, ascending=ascending)
    else:
        sort_order = "desc"

    raw_limit = raw_spec.get("limit", 10)
    try:
        limit = max(1, min(25, int(raw_limit)))
    except (TypeError, ValueError):
        limit = 10

    result = result.head(limit).reset_index(drop=True)

    sanitized_spec = {
        "intent": intent,
        "filters": sanitized_filters,
        "require_bowler": require_bowler,
        "sort_by": sort_by,
        "sort_order": "asc" if sort_order == "asc" else "desc",
        "limit": limit,
        "reason": reason,
    }
    return result, sanitized_spec, None


def _summarize_single_player(df: pd.DataFrame, player_name: str, format_scope: str) -> dict[str, Any]:
    """Build a compact Pandas-computed summary dictionary for one player."""
    all_rows = df[df["player"] == player_name].copy()
    available_formats = sorted(all_rows["format"].unique().tolist())

    if format_scope != "All":
        scoped_rows = all_rows[all_rows["format"] == format_scope].copy()
    else:
        scoped_rows = all_rows

    if scoped_rows.empty:
        return {
            "player": player_name,
            "team": str(all_rows["team"].iloc[0]) if not all_rows.empty else "Unknown",
            "available_formats_in_csv": available_formats,
            "single_format_only": len(available_formats) == 1,
            "has_data_in_selected_format": False,
            "selected_format": format_scope,
            "matches": 0,
            "runs": 0,
            "batting_avg_proxy": 0.0,
            "avg_strike_rate": 0.0,
            "wickets": 0,
            "avg_economy": 0.0,
            "format_breakdown": [],
        }

    total_matches = int(scoped_rows["matches"].sum())
    total_runs = int(scoped_rows["runs"].sum())
    total_wickets = int(scoped_rows["wickets"].sum())
    bat_avg_proxy = round(total_runs / total_matches, 2) if total_matches > 0 else 0.0
    avg_sr = round(float(scoped_rows["strike_rate"].mean()), 2)

    bowler_rows = scoped_rows[scoped_rows["economy"] > 0]
    avg_econ = round(float(bowler_rows["economy"].mean()), 2) if not bowler_rows.empty else 0.0

    breakdown = scoped_rows[
        ["format", "matches", "runs", "batting_avg_proxy", "strike_rate", "wickets", "economy"]
    ].to_dict(orient="records")

    return {
        "player": player_name,
        "team": str(scoped_rows["team"].iloc[0]),
        "available_formats_in_csv": available_formats,
        "single_format_only": len(available_formats) == 1,
        "has_data_in_selected_format": True,
        "selected_format": format_scope,
        "matches": total_matches,
        "runs": total_runs,
        "batting_avg_proxy": bat_avg_proxy,
        "avg_strike_rate": avg_sr,
        "wickets": total_wickets,
        "avg_economy": avg_econ,
        "format_breakdown": breakdown,
    }


def get_player_comparison_data(
    df: pd.DataFrame, player_a: str, player_b: str, format_scope: str = "All"
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """Compute Pandas summaries and comparison table for two selected players."""
    summary_a = _summarize_single_player(df, player_a, format_scope)
    summary_b = _summarize_single_player(df, player_b, format_scope)

    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Matches",
                player_a: summary_a["matches"],
                player_b: summary_b["matches"],
            },
            {
                "Metric": "Runs",
                player_a: summary_a["runs"],
                player_b: summary_b["runs"],
            },
            {
                "Metric": "Batting Avg Proxy (Runs/Match)",
                player_a: summary_a["batting_avg_proxy"],
                player_b: summary_b["batting_avg_proxy"],
            },
            {
                "Metric": "Avg Strike Rate",
                player_a: summary_a["avg_strike_rate"],
                player_b: summary_b["avg_strike_rate"],
            },
            {
                "Metric": "Wickets",
                player_a: summary_a["wickets"],
                player_b: summary_b["wickets"],
            },
            {
                "Metric": "Avg Economy (Bowlers)",
                player_a: summary_a["avg_economy"],
                player_b: summary_b["avg_economy"],
            },
        ]
    )

    return summary_a, summary_b, comp_df


def _summarize_single_team(df: pd.DataFrame, team_name: str, format_scope: str) -> dict[str, Any]:
    """Compute compact Pandas team statistics for match preview generation."""
    team_df = df[df["team"] == team_name].copy()
    if format_scope != "All":
        team_df = team_df[team_df["format"] == format_scope].copy()

    if team_df.empty:
        return {
            "team": team_name,
            "format_scope": format_scope,
            "has_data": False,
            "player_records": 0,
        }

    top_batters = (
        team_df.sort_values(by=["runs", "strike_rate"], ascending=[False, False])
        .head(2)
        [["player", "format", "matches", "runs", "batting_avg_proxy", "strike_rate"]]
        .to_dict(orient="records")
    )

    bowlers = team_df[(team_df["wickets"] > 0) & (team_df["economy"] > 0)]
    top_bowlers = (
        bowlers.sort_values(by=["wickets", "economy"], ascending=[False, True])
        .head(2)
        [["player", "format", "matches", "wickets", "economy"]]
        .to_dict(orient="records")
    )

    return {
        "team": team_name,
        "format_scope": format_scope,
        "has_data": True,
        "unique_players": int(team_df["player"].nunique()),
        "total_runs": int(team_df["runs"].sum()),
        "avg_batting_proxy": round(float(team_df["batting_avg_proxy"].mean()), 2),
        "avg_strike_rate": round(float(team_df["strike_rate"].mean()), 2),
        "total_wickets": int(team_df["wickets"].sum()),
        "avg_bowler_economy": round(float(bowlers["economy"].mean()), 2) if not bowlers.empty else 0.0,
        "top_batters": top_batters,
        "top_bowlers": top_bowlers,
    }


def get_team_match_summary(
    df: pd.DataFrame, team_a: str, team_b: str, format_scope: str = "All"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Pandas team summaries for both teams in a matchup."""
    return (
        _summarize_single_team(df, team_a, format_scope),
        _summarize_single_team(df, team_b, format_scope),
    )
