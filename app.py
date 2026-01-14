import streamlit as st
import requests
import pandas as pd
import numpy as np
import time

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Live Football Goal Predictor (Direct API)",
    page_icon="⚽",
    layout="wide"
)

# --- TŘÍDA PRO ZPRACOVÁNÍ DAT (DATA INGESTION) ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        # PŘÍMÉ API URL
        self.base_url = "https://v3.football.api-sports.io"
        # HLAVIČKA PRO PŘÍMÉ API
        self.headers = {
            "x-apisports-key": self.api_key
        }

    def get_live_fixtures(self):
        """Stáhne zápasy, které jsou LIVE (1H, HT, 2H)."""
        url = f"{self.base_url}/fixtures"
        querystring = {"live": "all"} 
        
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            data = response.json()
            
            # Kontrola chyb API
            if "errors" in data and data["errors"]:
                # API někdy vrací chyby jako list, někdy jako dict
                st.error(f"API Error: {data['errors']}")
                return []
                
            fixtures = []
            if 'response' in data:
                for item in data['response']:
                    status = item['fixture']['status']['short']
                    # Filtrujeme jen relevantní stavy
                    if status in ['1H', 'HT', '2H']: 
                        fixtures.append(item)
            return fixtures
        except Exception as e:
            st.error(f"Chyba při stahování zápasů: {e}")
            return []

    def get_fixture_stats(self, fixture_id):
        """Stáhne statistiky pro konkrétní zápas."""
        url = f"{self.base_url}/fixtures/statistics"
        querystring = {"fixture": fixture_id}
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            return response.json().get('response', [])
        except:
            return []

    def get_fixture_events(self, fixture_id):
        """Stáhne události (kvůli červeným kartám a penaltám)."""
        url = f"{self.base_url}/fixtures/events"
        querystring = {"fixture": fixture_id}
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            return response.json().get('response', [])
        except:
            return []

# --- POKROČILÁ ANALYTIKA (FEATURE ENGINEERING) ---
class MatchAnalyzer:
    @staticmethod
    def safe_get(stats_list, type_name):
        """Bezpečné získání hodnoty ze statistik API."""
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        if val is None: return 0
        if isinstance(val, str) and '%' in val:
            return float(val.replace('%', ''))
        return float(val)

    @staticmethod
    def calculate_proxy_xg(stats, events, team_id):
        """Vypočítá heuristické xG."""
        # Váhy
        W_PENALTY = 0.79
        W_SHOT_INSIDE = 0.13
        W_SHOT_OUTSIDE = 0.03
        W_SHOT_ON_TARGET_BONUS = 0.15
        
        # Data
        shots_inside = MatchAnalyzer.safe_get(stats, "Shots insidebox")
        shots_outside = MatchAnalyzer.safe_get(stats, "Shots outsidebox")
        shots_on_goal = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        
        # Penalty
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
        """Vypočítá Pressure Index (Momentum)."""
        da = MatchAnalyzer.safe_get(stats, "Dangerous Attacks")
        corners = MatchAnalyzer.safe_get(stats, "Corner Kicks")
        sog = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        possession = MatchAnalyzer.safe_get(stats, "Ball Possession")
        
        possession_diff = max(0, possession - 50)
        
        pi = (da * 1.0) + (corners * 3.0) + (sog * 5.0) + (possession_diff * 0.5)
        return round(pi, 1)

    @staticmethod
    def predict_goals(current_home_goals, current_away_goals, home_xg, away_xg, home_pi, away_pi, elapsed, has_red_card_home, has_red_card_away):
        """Predikční model (Bayesian Poisson logic)."""
        lambda_prior_match = 2.7
        time_scaling_factor = 90 / max(elapsed, 15)
        
        lambda_live_home = home_xg * time_scaling_factor
        lambda_live_away = away_xg * time_scaling_factor
        
        if home_pi > 40: lambda_live_home += 0.2
        if away_pi > 40: lambda_live_away += 0.2

        home_multiplier = 1.0
        away_multiplier = 1.0
        
        score_diff = current_home_goals - current_away_goals
        
        if score_diff == 0:
            home_multiplier, away_multiplier = 1.1, 1.1
        elif score_diff == -1:
            home_multiplier, away_multiplier = 1.35, 0.9
        elif score_diff == 1:
            home_multiplier, away_multiplier = 0.9, 1.35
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

st.title("⚽ AI Football Predictor: HT Strategy Engine")
st.markdown("Analýza živých dat z **API-Football Direct** (xG, Pressure Index, Predikce).")

# 1. Získání API Klíče (Priorita: Secrets > Sidebar Input)
api_key = None
if "FOOTBALL_API_KEY" in st.secrets:
    api_key = st.secrets["FOOTBALL_API_KEY"]
    st.sidebar.success("🔑 API Key načten ze systému")
else:
    api_key = st.sidebar.text_input("Zadej API Key (Dashboard)", type="password")

if api_key:
    engine = FootballDataEngine(api_key)
    
    if st.button("Načíst/Aktualizovat LIVE zápasy", type="primary"):
        with st.spinner("Stahuji živá data a počítám metriky..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.warning("Žádné živé zápasy (1H, HT, 2H) nenalezeny nebo chyba API.")
            else:
                match_data = []
                progress_bar = st.progress(0)
                
                for idx, f in enumerate(fixtures):
                    fid = f['fixture']['id']
                    home_name = f['teams']['home']['name']
                    away_name = f['teams']['away']['name']
                    home_id = f['teams']['home']['id']
                    away_id = f['teams']['away']['id']
                    status_short = f['fixture']['status']['short']
                    elapsed = f['fixture']['status']['elapsed']
                    
                    goals_home = f['goals']['home'] if f['goals']['home'] is not None else 0
                    goals_away = f['goals']['away'] if f['goals']['away'] is not None else 0
                    
                    # Fetch Stats & Events
                    stats_raw = engine.get_fixture_stats(fid)
                    events_raw = engine.get_fixture_events(fid)
                    
                    stats_home = []
                    stats_away = []
                    if len(stats_raw) == 2:
                        if stats_raw[0]['team']['id'] == home_id:
                            stats_home = stats_raw[0]['statistics']
                            stats_away = stats_raw[1]['statistics']
                        else:
                            stats_home = stats_raw[1]['statistics']
                            stats_away = stats_raw[0]['statistics']
                    
                    red_home = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == home_id for e in events_raw)
                    red_away = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == away_id for e in events_raw)
                    
                    analyzer = MatchAnalyzer()
                    xg_home = analyzer.calculate_proxy_xg(stats_home, events_raw, home_id)
                    xg_away = analyzer.calculate_proxy_xg(stats_away, events_raw, away_id)
                    pi_home = analyzer.calculate_pressure_index(stats_home)
                    pi_away = analyzer.calculate_pressure_index(stats_away)
                    
                    luck_home = goals_home - xg_home
                    luck_away = goals_away - xg_away
                    
                    pred_total = analyzer.predict_goals(
                        goals_home, goals_away, xg_home, xg_away, pi_home, pi_away, 
                        elapsed if elapsed else 45, red_home, red_away
                    )
                    
                    # Signals
                    signal = "-"
                    total_pi = pi_home + pi_away
                    total_xg = xg_home + xg_away
                    
                    if goals_home + goals_away == 0 and total_pi > 80 and total_xg > 1.5 and (elapsed is not None and elapsed >= 40):
                        signal = "🔥 OVER (Pressure)"
                    elif (goals_home == 0 and goals_away == 1 and pi_home > pi_away * 2) or \
                         (goals_away == 0 and goals_home == 1 and pi_away > pi_home * 2):
                        signal = "⚡ Late Goal Fav"
                    
                    sog_total = MatchAnalyzer.safe_get(stats_home, "Shots on Goal") + MatchAnalyzer.safe_get(stats_away, "Shots on Goal")
                    da_total = MatchAnalyzer.safe_get(stats_home, "Dangerous Attacks") + MatchAnalyzer.safe_get(stats_away, "Dangerous Attacks")
                    
                    if sog_total < 2 and da_total < 30 and (elapsed is not None and elapsed > 30):
                        signal = "❄️ UNDER (Dead)"

                    match_data.append({
                        "Fixture ID": fid,
                        "Čas": f"{elapsed}' ({status_short})",
                        "Domácí": home_name,
                        "Skóre": f"{goals_home} - {goals_away}",
                        "Hosté": away_name,
                        "xG (H-A)": f"{xg_home} - {xg_away}",
                        "PI (H-A)": f"{pi_home} - {pi_away}",
                        "Predikce Gólů": pred_total,
                        "Signal": signal,
                        "_stats_home": stats_home, "_stats_away": stats_away,
                        "_xg_home": xg_home, "_xg_away": xg_away,
                        "_pi_home": pi_home, "_pi_away": pi_away,
                        "_luck_home": luck_home, "_luck_away": luck_away
                    })
                    
                    progress_bar.progress((idx + 1) / len(fixtures))

                progress_bar.empty()
                
                # Uložení do session state aby data nezmizela při kliknutí
                st.session_state['match_data'] = match_data

    # --- ZOBRAZENÍ DAT ---
    if 'match_data' in st.session_state and st.session_state['match_data']:
        df = pd.DataFrame(st.session_state['match_data'])
        
        def highlight_signal(val):
            if '🔥' in val or '⚡' in val: return 'background-color: #d4edda; color: #155724; font-weight: bold'
            if '❄️' in val: return 'background-color: #f8d7da; color: #721c24; font-weight: bold'
            return ''

        st.subheader(f"Nalezeno {len(df)} aktivních zápasů")
        
        st.dataframe(
            df[["Čas", "Domácí", "Skóre", "Hosté", "Predikce Gólů", "Signal", "xG (H-A)", "PI (H-A)"]]
            .style.map(highlight_signal, subset=['Signal']),
            use_container_width=True
        )

        st.markdown("---")
        st.subheader("📊 Detail zápasu")
        
        # Selectbox
        options = df['Fixture ID'].values
        labels = [f"{df[df['Fixture ID']==x]['Domácí'].values[0]} vs {df[df['Fixture ID']==x]['Hosté'].values[0]}" for x in options]
        
        selected_match_id = st.selectbox("Vyber zápas:", options, format_func=lambda x: labels[np.where(options == x)[0][0]])
        
        if selected_match_id:
            row = df[df['Fixture ID'] == selected_match_id].iloc[0]
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Domácí xG", row['_xg_home'], delta=f"{row['_luck_home']:.2f} Luck")
                st.metric("Pressure Index (H)", row['_pi_home'])
            with c2:
                st.markdown(f"<h2 style='text-align: center'>{row['Skóre']}</h2>", unsafe_allow_html=True)
                st.markdown(f"<div style='text-align: center'>{row['Čas']}</div>", unsafe_allow_html=True)
                st.metric("Predikce Total", row['Predikce Gólů'])
            with c3:
                st.metric("Hosté xG", row['_xg_away'], delta=f"{row['_luck_away']:.2f} Luck")
                st.metric("Pressure Index (A)", row['_pi_away'])
            
            # Graf Střel
            shots_df = pd.DataFrame({
                "Typ": ["Na Bránu", "Mimo", "Z Vápna"],
                "Domácí": [
                    MatchAnalyzer.safe_get(row['_stats_home'], "Shots on Goal"),
                    MatchAnalyzer.safe_get(row['_stats_home'], "Shots off Goal"),
                    MatchAnalyzer.safe_get(row['_stats_home'], "Shots insidebox")
                ],
                "Hosté": [
                    MatchAnalyzer.safe_get(row['_stats_away'], "Shots on Goal"),
                    MatchAnalyzer.safe_get(row['_stats_away'], "Shots off Goal"),
                    MatchAnalyzer.safe_get(row['_stats_away'], "Shots insidebox")
                ]
            }).set_index("Typ")
            
            st.bar_chart(shots_df)

else:
    st.info("👈 Pro začátek zadej API Key v nastavení nebo v levém panelu.")
