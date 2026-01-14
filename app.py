import streamlit as st
import requests
import pandas as pd
import numpy as np

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Top 5 Leagues Predictor",
    page_icon="⚽",
    layout="wide"
)

# --- DEFINICE TOP LIG (ID podle API-Football) ---
TARGET_LEAGUES = [
    39,   # Premier League (England)
    140,  # La Liga (Spain)
    78,   # Bundesliga (Germany)
    135,  # Serie A (Italy)
    61,   # Ligue 1 (France)
    2,    # UEFA Champions League (Bonus)
    3     # UEFA Europa League (Bonus)
]

# --- TŘÍDA PRO ZPRACOVÁNÍ DAT ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {
            "x-apisports-key": self.api_key
        }

    def get_live_fixtures(self):
        """Stáhne zápasy a vyfiltruje pouze TOP ligy."""
        url = f"{self.base_url}/fixtures"
        querystring = {"live": "all"} 
        
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            data = response.json()
            
            if "errors" in data and data["errors"]:
                st.error(f"API Error: {data['errors']}")
                return []
                
            fixtures = []
            if 'response' in data:
                for item in data['response']:
                    # 1. FILTR STAVU (Pouze 1. poločas, Poločas, 2. poločas)
                    status = item['fixture']['status']['short']
                    if status not in ['1H', 'HT', '2H']:
                        continue
                        
                    # 2. FILTR LIGY (Pouze TOP 5 + UCL/UEL)
                    league_id = item['league']['id']
                    if league_id in TARGET_LEAGUES:
                        fixtures.append(item)
                        
            return fixtures
        except Exception as e:
            st.error(f"Chyba při stahování zápasů: {e}")
            return []

    def get_fixture_stats(self, fixture_id):
        url = f"{self.base_url}/fixtures/statistics"
        querystring = {"fixture": fixture_id}
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            return response.json().get('response', [])
        except:
            return []

    def get_fixture_events(self, fixture_id):
        url = f"{self.base_url}/fixtures/events"
        querystring = {"fixture": fixture_id}
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            return response.json().get('response', [])
        except:
            return []

# --- POKROČILÁ ANALYTIKA ---
class MatchAnalyzer:
    @staticmethod
    def safe_get(stats_list, type_name):
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        if val is None: return 0
        if isinstance(val, str) and '%' in val:
            return float(val.replace('%', ''))
        return float(val)

    @staticmethod
    def calculate_proxy_xg(stats, events, team_id):
        W_PENALTY = 0.79
        W_SHOT_INSIDE = 0.13
        W_SHOT_OUTSIDE = 0.03
        W_SHOT_ON_TARGET_BONUS = 0.15
        
        shots_inside = MatchAnalyzer.safe_get(stats, "Shots insidebox")
        shots_outside = MatchAnalyzer.safe_get(stats, "Shots outsidebox")
        shots_on_goal = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        
        penalty_count = 0
        for e in events:
            if e['team']['id'] == team_id and e['type'] == 'Goal' and e['detail'] == 'Penalty':
                penalty_count += 1
            elif e['team']['id'] == team_id and e['type'] == 'Missed Penalty':
                penalty_count += 1

        raw_xg = (shots_inside * W_SHOT_INSIDE) + (shots_outside * W_SHOT_OUTSIDE)
        accuracy_bonus = shots_on_goal * W_SHOT_ON_TARGET_BONUS
        penalty_xg = penalty_count * W_PENALTY
        
        return round(raw_xg + accuracy_bonus + penalty_xg, 2)

    @staticmethod
    def calculate_pressure_index(stats):
        da = MatchAnalyzer.safe_get(stats, "Dangerous Attacks")
        corners = MatchAnalyzer.safe_get(stats, "Corner Kicks")
        sog = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        possession = MatchAnalyzer.safe_get(stats, "Ball Possession")
        
        possession_diff = max(0, possession - 50)
        pi = (da * 1.0) + (corners * 3.0) + (sog * 5.0) + (possession_diff * 0.5)
        return round(pi, 1)

    @staticmethod
    def predict_goals(current_home_goals, current_away_goals, home_xg, away_xg, home_pi, away_pi, elapsed, has_red_card_home, has_red_card_away):
        lambda_prior_match = 2.8 # Mírně zvýšeno pro Top ligy (padá víc gólů)
        time_scaling_factor = 90 / max(elapsed, 15)
        
        lambda_live_home = home_xg * time_scaling_factor
        lambda_live_away = away_xg * time_scaling_factor
        
        if home_pi > 40: lambda_live_home += 0.25
        if away_pi > 40: lambda_live_away += 0.25

        home_multiplier = 1.0
        away_multiplier = 1.0
        score_diff = current_home_goals - current_away_goals
        
        if score_diff == 0:
            home_multiplier, away_multiplier = 1.1, 1.1
        elif score_diff == -1:
            home_multiplier, away_multiplier = 1.35, 0.90
        elif score_diff == 1:
            home_multiplier, away_multiplier = 0.90, 1.35
        elif abs(score_diff) >= 3:
            home_multiplier, away_multiplier = 0.6, 0.6
            
        if has_red_card_home: home_multiplier *= 0.55
        if has_red_card_away: away_multiplier *= 0.55

        weight_live = min(elapsed / 90.0 + 0.2, 0.8) 
        weight_prior = 1.0 - weight_live
        
        pred_home_final = ( (lambda_prior_match/2 * weight_prior) + (lambda_live_home * weight_live) ) * home_multiplier
        pred_away_final = ( (lambda_prior_match/2 * weight_prior) + (lambda_live_away * weight_live) ) * away_multiplier
        
        final_home = max(current_home_goals, pred_home_final)
        final_away = max(current_away_goals, pred_away_final)
        
        return round(final_home + final_away, 2)

# --- UI LOGIKA ---
st.title("⚽ Top 5 Leagues Live Predictor")
st.markdown("Filtr: **Premier League, La Liga, Bundesliga, Serie A, Ligue 1** (+ Champions/Europa League)")

# Načtení klíče
api_key = None
if "FOOTBALL_API_KEY" in st.secrets:
    api_key = st.secrets["FOOTBALL_API_KEY"]
    st.sidebar.success("🔑 API Key aktivní")
else:
    api_key = st.sidebar.text_input("Zadej API Key", type="password")

if api_key:
    engine = FootballDataEngine(api_key)
    
    if st.button("Načíst Top 5 Lig", type="primary"):
        with st.spinner("Hledám zápasy v top ligách..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.warning("Právě se nehraje žádný zápas v Top 5 ligách (nebo není HT/Live).")
            else:
                match_data = []
                progress_bar = st.progress(0)
                
                for idx, f in enumerate(fixtures):
                    fid = f['fixture']['id']
                    league_name = f['league']['name'] # Přidáme název ligy
                    home = f['teams']['home']['name']
                    away = f['teams']['away']['name']
                    home_id = f['teams']['home']['id']
                    away_id = f['teams']['away']['id']
                    status = f['fixture']['status']['short']
                    elapsed = f['fixture']['status']['elapsed']
                    score = f"{f['goals']['home']} - {f['goals']['away']}"
                    
                    goals_home = f['goals']['home'] if f['goals']['home'] is not None else 0
                    goals_away = f['goals']['away'] if f['goals']['away'] is not None else 0
                    
                    stats_raw = engine.get_fixture_stats(fid)
                    events_raw = engine.get_fixture_events(fid)
                    
                    has_stats = False
                    stats_home, stats_away = [], []
                    
                    if stats_raw and len(stats_raw) == 2:
                        has_stats = True
                        if stats_raw[0]['team']['id'] == home_id:
                            stats_home = stats_raw[0]['statistics']
                            stats_away = stats_raw[1]['statistics']
                        else:
                            stats_home = stats_raw[1]['statistics']
                            stats_away = stats_raw[0]['statistics']
                    
                    analyzer = MatchAnalyzer()
                    
                    if has_stats:
                        red_home = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == home_id for e in events_raw)
                        red_away = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == away_id for e in events_raw)
                        
                        xg_home = analyzer.calculate_proxy_xg(stats_home, events_raw, home_id)
                        xg_away = analyzer.calculate_proxy_xg(stats_away, events_raw, away_id)
                        pi_home = analyzer.calculate_pressure_index(stats_home)
                        pi_away = analyzer.calculate_pressure_index(stats_away)
                        
                        pred_total = analyzer.predict_goals(
                            goals_home, goals_away, xg_home, xg_away, pi_home, pi_away, 
                            elapsed if elapsed else 45, red_home, red_away
                        )
                        
                        # SIGNÁLY
                        signal = "-"
                        total_pi = pi_home + pi_away
                        total_xg = xg_home + xg_away
                        
                        if goals_home + goals_away == 0 and total_pi > 80 and total_xg > 1.5 and (elapsed is not None and elapsed >= 35):
                            signal = "🔥 OVER (Pressure)"
                        elif (goals_home == 0 and goals_away == 1 and pi_home > pi_away * 2) or \
                             (goals_away == 0 and goals_home == 1 and pi_away > pi_home * 2):
                            signal = "⚡ Late Goal Fav"
                        
                        sog_total = MatchAnalyzer.safe_get(stats_home, "Shots on Goal") + MatchAnalyzer.safe_get(stats_away, "Shots on Goal")
                        da_total = MatchAnalyzer.safe_get(stats_home, "Dangerous Attacks") + MatchAnalyzer.safe_get(stats_away, "Dangerous Attacks")
                        
                        if sog_total < 2 and da_total < 30 and (elapsed is not None and elapsed > 25):
                            signal = "❄️ UNDER (Dead)"

                        xg_display = f"{xg_home} - {xg_away}"
                        pi_display = f"{pi_home} - {pi_away}"
                        pred_display = pred_total
                    else:
                        # Top ligy by měly mít statistiky vždy, ale pro jistotu
                        xg_display, pi_display = "No Data", "No Data"
                        pred_display = 0
                        signal = "⚠️ No Stats"
                        xg_home, xg_away, pi_home, pi_away = 0,0,0,0
                        luck_home, luck_away = 0,0

                    match_data.append({
                        "Fixture ID": fid,
                        "Liga": league_name,
                        "Čas": f"{elapsed}'",
                        "Domácí": home,
                        "Skóre": score,
                        "Hosté": away,
                        "xG (H-A)": xg_display,
                        "PI (H-A)": pi_display,
                        "Predikce": pred_display,
                        "Signal": signal,
                        "_stats_home": stats_home, "_stats_away": stats_away,
                        "_xg_home": xg_home, "_xg_away": xg_away,
                        "_pi_home": pi_home, "_pi_away": pi_away,
                        "_luck_home": goals_home - xg_home, "_luck_away": goals_away - xg_away
                    })
                    progress_bar.progress((idx + 1) / len(fixtures))

                progress_bar.empty()
                st.session_state['match_data_top5'] = match_data

    # --- ZOBRAZENÍ ---
    if 'match_data_top5' in st.session_state and st.session_state['match_data_top5']:
        df = pd.DataFrame(st.session_state['match_data_top5'])
        
        def highlight_signal(val):
            if '🔥' in val or '⚡' in val: return 'background-color: #d4edda; color: #155724; font-weight: bold'
            if '❄️' in val: return 'background-color: #f8d7da; color: #721c24; font-weight: bold'
            return ''

        st.dataframe(
            df[["Liga", "Čas", "Domácí", "Skóre", "Hosté", "Predikce", "Signal", "xG (H-A)", "PI (H-A)"]]
            .style.map(highlight_signal, subset=['Signal']),
            use_container_width=True
        )
        
        # Detail view
        st.markdown("---")
        match_ids = df['Fixture ID'].values
        if len(match_ids) > 0:
            selected_id = st.selectbox("Detail zápasu:", match_ids, format_func=lambda x: f"{df[df['Fixture ID']==x]['Domácí'].values[0]} vs {df[df['Fixture ID']==x]['Hosté'].values[0]}")
            
            if selected_id:
                row = df[df['Fixture ID'] == selected_id].iloc[0]
                
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Domácí xG", row['_xg_home'], delta=f"{row['_luck_home']:.2f} Luck")
                    st.metric("Pressure Index (H)", row['_pi_home'])
                with c2:
                    st.markdown(f"<h2 style='text-align: center'>{row['Skóre']}</h2>", unsafe_allow_html=True)
                    st.caption(row['Liga'])
                    st.metric("Predikce Total", row['Predikce'])
                with c3:
                    st.metric("Hosté xG", row['_xg_away'], delta=f"{row['_luck_away']:.2f} Luck")
                    st.metric("Pressure Index (A)", row['_pi_away'])
                
                # Graf
                st.bar_chart(pd.DataFrame({
                    "Metric": ["Střely na bránu", "Mimo", "Vápno", "Rohy"],
                    "Domácí": [
                        MatchAnalyzer.safe_get(row['_stats_home'], "Shots on Goal"),
                        MatchAnalyzer.safe_get(row['_stats_home'], "Shots off Goal"),
                        MatchAnalyzer.safe_get(row['_stats_home'], "Shots insidebox"),
                        MatchAnalyzer.safe_get(row['_stats_home'], "Corner Kicks")
                    ],
                    "Hosté": [
                        MatchAnalyzer.safe_get(row['_stats_away'], "Shots on Goal"),
                        MatchAnalyzer.safe_get(row['_stats_away'], "Shots off Goal"),
                        MatchAnalyzer.safe_get(row['_stats_away'], "Shots insidebox"),
                        MatchAnalyzer.safe_get(row['_stats_away'], "Corner Kicks")
                    ]
                }).set_index("Metric"))
else:
    st.info("👈 API Key nutný.")
