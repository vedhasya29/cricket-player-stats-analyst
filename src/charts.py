"""Interactive Plotly charts for format leaderboards and player comparisons."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_format_batting_chart(bat_df: pd.DataFrame, fmt: str) -> go.Figure:
    """Create a horizontal bar chart of top run-scorers for a format."""
    plot_df = bat_df.sort_values("runs", ascending=True)
    fig = px.bar(
        plot_df,
        x="runs",
        y="player",
        color="strike_rate",
        orientation="h",
        text="runs",
        hover_data=["team", "matches", "batting_avg_proxy", "strike_rate"],
        color_continuous_scale=["#0F766E", "#10B981", "#F59E0B"],
        title=f"{fmt} Top Run Scorers (Colored by Strike Rate)",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 32, 48, 0.55)",
        font_color="#E2E8F0",
        xaxis_title="Total Runs",
        yaxis_title="",
        coloraxis_colorbar_title="Strike Rate",
        margin=dict(l=10, r=20, t=45, b=20),
        height=380,
    )
    fig.update_traces(textposition="outside")
    return fig


def build_format_bowling_chart(bowl_df: pd.DataFrame, fmt: str) -> go.Figure:
    """Create a horizontal bar chart of top wicket-takers colored by economy."""
    plot_df = bowl_df.sort_values("wickets", ascending=True)
    fig = px.bar(
        plot_df,
        x="wickets",
        y="player",
        color="economy",
        orientation="h",
        text="wickets",
        hover_data=["team", "matches", "economy", "wickets_per_match"],
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        title=f"{fmt} Top Wicket Takers (Lower Economy = Better)",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 32, 48, 0.55)",
        font_color="#E2E8F0",
        xaxis_title="Total Wickets",
        yaxis_title="",
        coloraxis_colorbar_title="Economy",
        margin=dict(l=10, r=20, t=45, b=20),
        height=380,
    )
    fig.update_traces(textposition="outside")
    return fig


def build_player_comparison_radar(
    summary_a: dict[str, Any], summary_b: dict[str, Any]
) -> go.Figure:
    """Build a normalized 0-100 Plotly radar chart comparing two players."""
    categories = [
        "Matches",
        "Runs",
        "Bat Avg Proxy",
        "Strike Rate",
        "Wickets",
        "Economy Control",
    ]

    # Economy control: lower positive economy is better; 0 if non-bowler
    def econ_control(val: float) -> float:
        return round(max(0.0, 12.0 - val), 2) if val > 0 else 0.0

    raw_a = [
        float(summary_a["matches"]),
        float(summary_a["runs"]),
        float(summary_a["batting_avg_proxy"]),
        float(summary_a["avg_strike_rate"]),
        float(summary_a["wickets"]),
        econ_control(float(summary_a["avg_economy"])),
    ]
    raw_b = [
        float(summary_b["matches"]),
        float(summary_b["runs"]),
        float(summary_b["batting_avg_proxy"]),
        float(summary_b["avg_strike_rate"]),
        float(summary_b["wickets"]),
        econ_control(float(summary_b["avg_economy"])),
    ]

    norm_a = []
    norm_b = []
    for a_val, b_val in zip(raw_a, raw_b):
        denom = max(a_val, b_val, 1.0)
        norm_a.append(round((a_val / denom) * 100.0, 1))
        norm_b.append(round((b_val / denom) * 100.0, 1))

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=norm_a + [norm_a[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=summary_a["player"],
            line_color="#10B981",
            fillcolor="rgba(16, 185, 129, 0.28)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=norm_b + [norm_b[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=summary_b["player"],
            line_color="#F59E0B",
            fillcolor="rgba(245, 158, 11, 0.25)",
        )
    )

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(19, 32, 48, 0.65)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148, 163, 184, 0.25)"),
            angularaxis=dict(gridcolor="rgba(148, 163, 184, 0.25)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0",
        title="Relative Performance Radar (Normalized 0-100)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=55, b=55),
        height=430,
    )
    return fig


def build_player_comparison_bar(
    summary_a: dict[str, Any], summary_b: dict[str, Any]
) -> go.Figure:
    """Build a grouped bar chart comparing key numeric metrics for two players."""
    metrics = ["Matches", "Runs", "Batting Avg Proxy", "Avg Strike Rate", "Wickets", "Avg Economy"]
    vals_a = [
        summary_a["matches"],
        summary_a["runs"],
        summary_a["batting_avg_proxy"],
        summary_a["avg_strike_rate"],
        summary_a["wickets"],
        summary_a["avg_economy"],
    ]
    vals_b = [
        summary_b["matches"],
        summary_b["runs"],
        summary_b["batting_avg_proxy"],
        summary_b["avg_strike_rate"],
        summary_b["wickets"],
        summary_b["avg_economy"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(name=summary_a["player"], x=metrics, y=vals_a, marker_color="#10B981", text=vals_a, textposition="auto"),
            go.Bar(name=summary_b["player"], x=metrics, y=vals_b, marker_color="#F59E0B", text=vals_b, textposition="auto"),
        ]
    )
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 32, 48, 0.55)",
        font_color="#E2E8F0",
        title="Side-by-Side Raw Stats Comparison",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=45, b=55),
        height=430,
    )
    return fig
