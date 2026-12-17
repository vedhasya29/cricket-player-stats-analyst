"""Cricket Player Stats Analyst - Streamlit Application (AI-29)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import (
    build_format_batting_chart,
    build_format_bowling_chart,
    build_player_comparison_bar,
    build_player_comparison_radar,
)
from src.data_handler import (
    REQUIRED_COLUMNS,
    get_dataset_kpis,
    get_format_leaderboards,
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

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "player_stats.csv"

st.set_page_config(
    page_title="Cricket Player Stats Analyst",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom cricket-stadium CSS styling
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #064E3B 0%, #0F172A 65%, #1E293B 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
    }
    .hero-subtitle {
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0.7rem;
        font-size: 1rem;
    }
    .data-badge {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-radius: 999px;
        padding: 0.22rem 0.75rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.45rem;
    }
    .warn-badge {
        display: inline-block;
        background-color: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-radius: 999px;
        padding: 0.22rem 0.75rem;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .ai-box {
        background-color: #132030;
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_data_label(extra: str = "") -> None:
    """Display mandatory CSV-grounding badge on AI outputs."""
    extra_html = f'<span class="warn-badge">{extra}</span>' if extra else ""
    st.markdown(
        f'<span class="data-badge">Data as per uploaded file</span>{extra_html}',
        unsafe_allow_html=True,
    )


def main() -> None:
    api_key, groq_model = get_groq_config()

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">🏏 Cricket Player Stats Analyst</div>
            <div class="hero-subtitle">
                Stat-backed cricket analytics, format leaderboards, natural-language Q&A, player comparisons, and grounded match previews.
            </div>
            <span class="data-badge">Data as per uploaded file</span>
            <span class="data-badge">Pandas Calculations</span>
            <span class="warn-badge">Groq Model: {groq_model}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: CSV Upload & Settings
    with st.sidebar:
        st.header("📂 Dataset Input")
        uploaded_file = st.file_uploader(
            "Upload Cricket Stats CSV",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
        )
        use_sample = st.checkbox(
            "Use bundled sample dataset (data/player_stats.csv)",
            value=uploaded_file is None,
            disabled=uploaded_file is not None,
        )

        st.divider()
        st.header("🔐 AI Configuration")
        if api_key:
            st.success(f"Groq API Key loaded ({groq_model})")
        else:
            st.warning(
                "GROQ_API_KEY not found. Add it to `.env` locally or Streamlit App Secrets to use AI Q&A, comparisons, and match previews."
            )

        st.divider()
        st.caption(
            "**Responsible AI & Accuracy Guardrails**\n"
            "- Every statistic comes strictly from the active CSV.\n"
            "- Counts, averages, filters, and rankings run in Pandas.\n"
            "- Only filtered rows/summaries are sent to Groq."
        )

    # Load and Validate CSV
    df: pd.DataFrame | None = None
    data_source_name = ""

    if uploaded_file is not None:
        data_source_name = uploaded_file.name
        df, errors = load_and_validate_csv(uploaded_file)
        if errors:
            st.error("❌ CSV Validation Failed")
            for err in errors:
                st.write(f"- {err}")
            st.info(
                f"Expected CSV columns: `{', '.join(REQUIRED_COLUMNS)}` with `format` in `T20`, `ODI`, `Test`."
            )
            st.stop()
    elif use_sample:
        data_source_name = "data/player_stats.csv (Sample)"
        if not SAMPLE_CSV_PATH.exists():
            st.error("Bundled sample dataset `data/player_stats.csv` was not found.")
            st.stop()
        df, errors = load_and_validate_csv(SAMPLE_CSV_PATH)
        if errors:
            st.error("❌ Sample CSV Validation Failed")
            for err in errors:
                st.write(f"- {err}")
            st.stop()
    else:
        st.info("👈 Upload a cricket stats CSV file or enable the bundled sample dataset in the sidebar to begin.")
        st.stop()

    assert df is not None

    # Top KPI Strip
    kpis = get_dataset_kpis(df)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Rows Loaded", f"{kpis['total_rows']}")
    k2.metric("Unique Players", f"{kpis['unique_players']}")
    k3.metric("Teams", f"{kpis['unique_teams']}")
    k4.metric("Total Runs (CSV)", f"{kpis['total_runs']:,}")
    k5.metric("Total Wickets (CSV)", f"{kpis['total_wickets']:,}")

    st.caption(f"Active Dataset: **{data_source_name}** | Formats detected: {', '.join(kpis['formats_present'])}")

    tab_preview, tab_leaderboards, tab_qa, tab_compare, tab_preview_note = st.tabs(
        [
            "📋 Dataset Preview",
            "🏆 Format Leaderboards",
            "💬 AI Q&A",
            "⚖️ Player Comparison",
            "📝 Match Preview",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Dataset Preview & Pandas Computed Metrics
    # -------------------------------------------------------------------------
    with tab_preview:
        st.subheader("Uploaded Cricket Dataset & Pandas-Computed Proxies")
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            selected_teams = st.multiselect(
                "Filter by Team",
                options=sorted(df["team"].unique().tolist()),
                default=[],
            )
        with col_f2:
            selected_formats = st.multiselect(
                "Filter by Format",
                options=sorted(df["format"].unique().tolist()),
                default=[],
            )

        preview_df = df.copy()
        if selected_teams:
            preview_df = preview_df[preview_df["team"].isin(selected_teams)]
        if selected_formats:
            preview_df = preview_df[preview_df["format"].isin(selected_formats)]

        st.dataframe(preview_df, width="stretch", hide_index=True)
        st.caption(
            "`batting_avg_proxy = runs / matches` | `wickets_per_match = wickets / matches` | "
            "`bat_rank` and `bowl_rank` are computed per format using Pandas."
        )

    # -------------------------------------------------------------------------
    # TAB 2: Format-wise Leaderboards
    # -------------------------------------------------------------------------
    with tab_leaderboards:
        st.subheader("Format-Wise Player Rankings & Leaderboards")
        avail_formats = [f for f in ["T20", "ODI", "Test"] if f in df["format"].unique()]
        if not avail_formats:
            st.warning("No valid cricket formats found in the dataset.")
        else:
            c_fmt, c_top = st.columns([2, 1])
            with c_fmt:
                chosen_fmt = st.radio("Select Format", options=avail_formats, horizontal=True)
            with c_top:
                top_n = st.slider("Top Players", min_value=5, max_value=15, value=10)

            bat_board, bowl_board = get_format_leaderboards(df, chosen_fmt, top_n=top_n)

            col_bat, col_bowl = st.columns(2)
            with col_bat:
                st.markdown(f"#### 🏏 {chosen_fmt} Batting Leaderboard")
                if bat_board.empty:
                    st.info(f"No batting records for {chosen_fmt}.")
                else:
                    st.dataframe(bat_board, width="stretch", hide_index=True)
                    st.plotly_chart(build_format_batting_chart(bat_board, chosen_fmt), width="stretch")

            with col_bowl:
                st.markdown(f"#### 🎯 {chosen_fmt} Bowling Leaderboard")
                if bowl_board.empty:
                    st.info(f"No bowlers with wickets > 0 and economy > 0 in {chosen_fmt}.")
                else:
                    st.dataframe(bowl_board, width="stretch", hide_index=True)
                    st.plotly_chart(build_format_bowling_chart(bowl_board, chosen_fmt), width="stretch")

    # -------------------------------------------------------------------------
    # TAB 3: Natural Language Q&A -> Validated Filter JSON -> Pandas -> AI Summary
    # -------------------------------------------------------------------------
    with tab_qa:
        st.subheader("Ask Plain-English Questions About the Uploaded CSV")
        st.caption(
            "Your question is converted by Groq into a strict JSON filter, executed in Pandas, "
            "and summarized using ONLY the matching CSV rows."
        )

        example_questions = [
            "Best T20 bowler with economy under 7",
            "Top 5 ODI run scorers from India",
            "Players with Test batting_avg_proxy above 55",
            "Show stats for MS Dhoni",
        ]
        ex_cols = st.columns(len(example_questions))
        for idx, ex_q in enumerate(example_questions):
            if ex_cols[idx].button(ex_q, key=f"ex_q_{idx}", width="stretch"):
                st.session_state["qa_question_input"] = ex_q

        question = st.text_input(
            "Enter your cricket stats question",
            key="qa_question_input",
            placeholder="e.g., best T20 bowler with economy under 7",
        )

        if st.button("🔍 Analyze Question", type="primary"):
            if not api_key:
                st.error("GROQ_API_KEY is missing. Configure it in `.env` or Streamlit Secrets first.")
            elif not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Translating question into filter JSON via Groq..."):
                    raw_spec, err = question_to_filter_json(question, api_key=api_key, model=groq_model)

                if err or raw_spec is None:
                    st.error(err or "Failed to generate filter JSON.")
                else:
                    filtered_df, sanitized_spec, filter_err = validate_and_apply_filter(df, raw_spec)

                    st.markdown("#### 1. Filter JSON Applied")
                    st.json(sanitized_spec if sanitized_spec else raw_spec)

                    if filter_err:
                        st.warning(f"⚠️ {filter_err}")
                    elif filtered_df.empty:
                        st.warning(
                            "No matching records found in the uploaded CSV for this filter. "
                            "Data as per uploaded file."
                        )
                    else:
                        st.markdown("#### 2. Pandas Filtered Result Table")
                        display_cols = [
                            "player",
                            "team",
                            "format",
                            "matches",
                            "runs",
                            "batting_avg_proxy",
                            "strike_rate",
                            "wickets",
                            "economy",
                        ]
                        st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

                        st.markdown("#### 3. Stat-Backed Answer")
                        with st.spinner("Generating CSV-grounded answer via Groq..."):
                            answer_text, sum_err = summarize_qa_results(
                                question, sanitized_spec, filtered_df, api_key=api_key, model=groq_model
                            )
                        if sum_err:
                            st.error(sum_err)
                        else:
                            render_data_label()
                            st.markdown(f'<div class="ai-box">{answer_text}</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # TAB 4: Player Comparison + Interactive Charts
    # -------------------------------------------------------------------------
    with tab_compare:
        st.subheader("Head-to-Head Player Comparison")
        players_list = sorted(df["player"].unique().tolist())

        if len(players_list) < 2:
            st.warning("Need at least 2 distinct players in the dataset to compare.")
        else:
            c1, c2, c3 = st.columns([2, 2, 1.4])
            with c1:
                player_a = st.selectbox("Select Player A", options=players_list, index=0)
            with c2:
                default_b = 1 if len(players_list) > 1 else 0
                player_b = st.selectbox("Select Player B", options=players_list, index=default_b)
            with c3:
                format_scope = st.selectbox("Format Scope", options=["All", "T20", "ODI", "Test"], index=0)

            if player_a == player_b:
                st.warning("Please select two different players to compare.")
            else:
                summary_a, summary_b, comp_df = get_player_comparison_data(
                    df, player_a, player_b, format_scope=format_scope
                )

                # Edge-case banners for single-format players or missing format coverage
                for summary in (summary_a, summary_b):
                    if summary["single_format_only"]:
                        only_fmt = summary["available_formats_in_csv"][0]
                        st.info(
                            f"ℹ️ **{summary['player']}** appears in **only one format ({only_fmt})** in the uploaded CSV."
                        )
                    if not summary["has_data_in_selected_format"]:
                        st.warning(
                            f"⚠️ **{summary['player']}** has no records in **{format_scope}** "
                            f"(available in: {', '.join(summary['available_formats_in_csv'])})."
                        )

                st.markdown("#### Pandas Side-by-Side Metrics")
                st.dataframe(comp_df, width="stretch", hide_index=True)

                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    st.plotly_chart(build_player_comparison_radar(summary_a, summary_b), width="stretch")
                with chart_col2:
                    st.plotly_chart(build_player_comparison_bar(summary_a, summary_b), width="stretch")

                if st.button("✨ Generate AI Player Comparison", type="primary"):
                    if not api_key:
                        st.error("GROQ_API_KEY is missing. Configure it in `.env` or Streamlit Secrets first.")
                    else:
                        with st.spinner("Generating stat-grounded player comparison via Groq..."):
                            comp_text, comp_err = generate_player_comparison(
                                summary_a, summary_b, format_scope, api_key=api_key, model=groq_model
                            )
                        if comp_err:
                            st.error(comp_err)
                        else:
                            render_data_label(f"Scope: {format_scope}")
                            st.markdown(f'<div class="ai-box">{comp_text}</div>', unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # TAB 5: AI Match Preview (Max 150 Words)
    # -------------------------------------------------------------------------
    with tab_preview_note:
        st.subheader("Team Match-Preview Generator (Max 150 Words)")
        teams_list = sorted(df["team"].unique().tolist())

        if len(teams_list) < 2:
            st.warning("Need at least 2 distinct teams in the dataset to generate a match preview.")
        else:
            mc1, mc2, mc3 = st.columns([2, 2, 1.4])
            with mc1:
                team_a = st.selectbox("Select Team A", options=teams_list, index=0, key="mp_team_a")
            with mc2:
                team_b = st.selectbox("Select Team B", options=teams_list, index=1, key="mp_team_b")
            with mc3:
                mp_format = st.selectbox("Format", options=["All", "T20", "ODI", "Test"], index=1, key="mp_fmt")

            if team_a == team_b:
                st.warning("Please select two different teams for the match preview.")
            else:
                team_a_sum, team_b_sum = get_team_match_summary(df, team_a, team_b, format_scope=mp_format)

                sc1, sc2 = st.columns(2)
                with sc1:
                    st.markdown(f"#### {team_a} (Pandas Summary)")
                    if not team_a_sum["has_data"]:
                        st.warning(f"No {mp_format} data for {team_a}.")
                    else:
                        st.json(team_a_sum)
                with sc2:
                    st.markdown(f"#### {team_b} (Pandas Summary)")
                    if not team_b_sum["has_data"]:
                        st.warning(f"No {mp_format} data for {team_b}.")
                    else:
                        st.json(team_b_sum)

                if st.button("📰 Generate Match Preview (≤ 150 Words)", type="primary"):
                    if not api_key:
                        st.error("GROQ_API_KEY is missing. Configure it in `.env` or Streamlit Secrets first.")
                    elif not team_a_sum["has_data"] or not team_b_sum["has_data"]:
                        st.warning("Both selected teams must have records in the chosen format.")
                    else:
                        with st.spinner("Writing grounded match preview via Groq..."):
                            preview_text, mp_err = generate_match_preview(
                                team_a,
                                team_b,
                                team_a_sum,
                                team_b_sum,
                                mp_format,
                                api_key=api_key,
                                model=groq_model,
                            )
                        if mp_err:
                            st.error(mp_err)
                        else:
                            word_count = len((preview_text or "").split())
                            render_data_label(f"{word_count} / 150 words")
                            st.markdown(f'<div class="ai-box">{preview_text}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
