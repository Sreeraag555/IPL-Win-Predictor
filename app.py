import streamlit as st
import pickle
import pandas as pd
import plotly.express as px


st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="wide"
)

# Load files
@st.cache_resource
def load_assets():
    pipe = pickle.load(open("pipe.pkl", "rb"))
    teams = pickle.load(open("teams.pkl", "rb"))
    cities = pickle.load(open("cities.pkl", "rb"))
    return pipe, teams, cities

pipe, teams, cities = load_assets()

page = st.sidebar.radio(
    "Navigation",
    [
        "Win Predictor",
        "Team Analytics"
    ]
)


if page == "Win Predictor":
    left, center, right = st.columns([1, 3, 1])

    with center:
        st.markdown(
            "<h1 style='text-align: center;'>🏏 IPL Win Probability Predictor</h1>",
            unsafe_allow_html=True
        )
        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            batting_team = st.selectbox(
                "Batting Team",
                teams
            )

            available_bowling_teams = [
                team for team in teams
                if team != batting_team
            ]

        with col2:
            bowling_team = st.selectbox(
                "Bowling Team",
                available_bowling_teams
            )

        col3, col4 = st.columns(2)

        with col3:
            city = st.selectbox(
                "City",
                cities
            )

        with col4:
            target = st.number_input(
                "Target",
                min_value=1,
                value=180
            )

        col5, col6 = st.columns(2)

        with col5:
            score = st.number_input(
                "Current Score",
                min_value=0,
                value=100
            )

        with col6:
            wickets = st.number_input(
                "Wickets Fallen",
                min_value=0,
                max_value=10,
                value=3
            )
        col6, col7 = st.columns(2)

        with col6:
            overs = st.number_input(
                "Overs",
                min_value=0,
                max_value=20,
                value=10
            )

        with col7:
            balls = st.number_input(
                "Balls",
                min_value=0,
                max_value=5,
                value=0
            )

        predict = st.button(
            "🚀 Predict Win Probability",
            use_container_width=True
        )

        if predict:
            if score >= target:
                st.success(f"{batting_team} has already won the match!")
                st.stop()
            runs_left = target - score

            balls_bowled = overs * 6 + balls

            balls_left = 120 - balls_bowled
            if balls_left < 0:
                st.error("Invalid match state.")
                st.stop()

            wickets_left = 10 - wickets

            if balls_bowled == 0:
                crr = 0
            else:
                crr = score * 6 / balls_bowled

            rrr = 0 if balls_left == 0 else (runs_left * 6) / balls_left

            if overs == 20 and balls > 0:
                st.error("Invalid overs. Maximum is 20.0")
                st.stop()

            if overs == 20 and balls == 0:
                st.warning("Match is already completed.")
                st.stop()
            if wickets == 10:
                st.error("All wickets have fallen. Innings is over.")
                st.stop()

            input_df = pd.DataFrame({
                'batting_team': [batting_team],
                'bowling_team': [bowling_team],
                'city': [city],
                'runs_left': [runs_left],
                'balls_left': [balls_left],
                'wickets_left': [wickets_left],
                'crr': [crr],
                'rrr': [rrr]
            })

            result = pipe.predict_proba(input_df)
            win_probability = result[0][1]
            lose_probability = result[0][0]

            st.info(
                f"{batting_team} need {runs_left} runs from "
                f"{balls_left} balls with {wickets_left} wickets remaining."
            )

            if win_probability >= 0.75:
                st.success(f"🟢 {batting_team} are strong favourites")

            elif win_probability >= 0.55:
                st.info(f"🔵 {batting_team} have a slight edge")

            elif win_probability >= 0.45:
                st.warning("🟡 Match is evenly poised")

            else:
                st.error(f"🔴 {bowling_team} are favourites")

            st.subheader("Win Probability")

            col1, col2 = st.columns(2)

            with col1:
                st.progress(int(win_probability * 100))
                st.success(f"{batting_team}: {win_probability * 100:.2f}%")

            with col2:
                st.progress(int(lose_probability * 100))
                st.info(f"{bowling_team}: {lose_probability * 100:.2f}%")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Current Run Rate",
                    f"{crr:.2f}",
                    delta=f"{crr - rrr:.2f}"
                )

            with col2:
                st.metric(
                    "Required Run Rate",
                    f"{rrr:.2f}"
                )


elif page == "Team Analytics":
    left, center, right = st.columns([1, 3, 1])

    with center:

        st.title("📊 IPL Team Analytics")
        st.divider()


        @st.cache_data
        def load_data():
            return pd.read_csv("IPL(2008-2025).csv", low_memory=False)


        df = load_data()

        selected_team = st.selectbox(
            "Select Team",
            sorted(df['batting_team'].dropna().unique())
        )

        team_matches = df[
            (df['batting_team'] == selected_team) |
            (df['bowling_team'] == selected_team)
            ]

        matches_played = team_matches['match_id'].nunique()

        wins = df[df['match_won_by'] == selected_team]['match_id'].nunique()

        win_percentage = round((wins / matches_played) * 100, 2)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Matches Played",
                matches_played
            )

        with col2:
            st.metric(
                "Wins",
                wins
            )

        with col3:
            st.metric(
                "Win %",
                f"{win_percentage}%"
            )

        team_batting = df[df['batting_team'] == selected_team]

        team_scores = (
            team_batting.groupby(['match_id', 'innings'])['team_runs']
            .max()
            .reset_index()
        )

        highest_score = team_scores['team_runs'].max()

        avg_score = round(
            team_scores['team_runs'].mean(),
            2
        )

        st.metric(
            "Highest Team Score",
            highest_score
        )

        st.metric(
            "Average Team Score",
            avg_score
        )

        team_wins = (
            df[['match_id', 'match_won_by']]
            .drop_duplicates()
            ['match_won_by']
            .value_counts()
            .reset_index()
        )

        team_wins.columns = ['Team', 'Wins']

        fig = px.bar(
            team_wins.head(10),
            x='Team',
            y='Wins',
            title='Top Teams by Total Wins'
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.histogram(
            team_scores,
            x='team_runs',
            nbins=20,
            title=f'{selected_team} Score Distribution'
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )







