import streamlit as st
import requests
import pandas as pd
import numpy as np
import time

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Live Football Goal Predictor",
    page_icon="⚽",
    layout="wide"
)

# --- TŘÍDA PRO ZPRACOVÁNÍ DAT (DATA INGESTION) ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://api-football-v1.p.rapidapi.com/v3"
        self.headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "api-football-v1.p.rapidapi.com"
        }

    def get_live_fixtures(self):
        """Stáhne zápasy, které jsou LIVE (1. poločas nebo Poločas)."""
        url = f"{self.base_url}/fixtures"
        # live=all by stáhlo vše, my chceme ideálně jen 1H a HT pro tento model
        # API-Football umožňuje 'live=all', filtrování uděláme v Pythonu pro přesnost
        querystring = {"live": "all"} 
        
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            data = response.json()
            
            # Rate limit check
            if "errors" in data and data["errors"]:
                st.error(f"API Error: {data['errors']}")
                return []
                
            fixtures = []
            for item in data['response']:
                status = item['fixture']['status']['short']
                # Zaměřujeme se na 1. poločas (1H) a Poločas (HT)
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
        """Stáhne události (kvůli červeným kartám)."""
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
        """Bezpečné získání hodnoty ze statistik API (které jsou seznam slovníků)."""
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        if val is None: return 0
        if isinstance(val, str) and '%' in val: # Ošetření procent (Ball Possession)
            return float(val.replace('%', ''))
        return float(val)

    @staticmethod
    def calculate_proxy_xg(stats, events, team_id):
        """
        Vypočítá heuristické xG na základě střel a nebezpečných útoků.
        Vychází z bodu 2.1 zadání.
        """
        # Váhy
        W_PENALTY = 0.79
        W_SHOT_INSIDE = 0.13
        W_SHOT_OUTSIDE = 0.03
        W_SHOT_ON_TARGET_BONUS = 0.15
        
        # Data
        shots_inside = MatchAnalyzer.safe_get(stats, "Shots insidebox")
        shots_outside = MatchAnalyzer.safe_get(stats, "Shots outsidebox")
        shots_on_goal = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        
        # Penalty (z eventů)
        penalty_count = 0
        for e in events:
            if e['team']['id'] == team_id and e['type'] == 'Goal' and e['detail'] == 'Penalty':
                penalty_count += 1
            elif e['team']['id'] == team_id and e['type'] == 'Missed Penalty':
                penalty_count += 1

        # Výpočet
        raw_xg = (shots_inside * W_SHOT_INSIDE) + (shots_outside * W_SHOT_OUTSIDE)
        accuracy_bonus = shots_on_goal * W_SHOT_ON_TARGET_BONUS
        penalty_xg = penalty_count * W_PENALTY
        
        return round(raw_xg + accuracy_bonus + penalty_xg, 2)

    @staticmethod
    def calculate_pressure_index(stats):
        """
        Vypočítá Pressure Index (Momentum).
        Bod 2.2 zadání.
        """
        da = MatchAnalyzer.safe_get(stats, "Dangerous Attacks")
        corners = MatchAnalyzer.safe_get(stats, "Corner Kicks")
        sog = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        possession = MatchAnalyzer.safe_get(stats, "Ball Possession") # např. 55
        
        possession_diff = max(0, possession - 50)
        
        # PI Formula
        pi = (da * 1.0) + (corners * 3.0) + (sog * 5.0) + (possession_diff * 0.5)
        return round(pi, 1)

    @staticmethod
    def predict_goals(current_home_goals, current_away_goals, home_xg, away_xg, home_pi, away_pi, elapsed, has_red_card_home, has_red_card_away):
        """
        Predikční model (Bayesian Poisson logic z bodu 3).
        Vrací predikovaný počet gólů do konce zápasu.
        """
        # 1. Prior (Statický průměr ligy, zjednodušeno na 1.35 na poločas = 2.7 na zápas)
        lambda_prior_match = 2.7
        
        # 2. Live Performance (Projected)
        # Pokud je teprve 20. minuta, musíme xG extrapolovat na celých 90 min
        time_scaling_factor = 90 / max(elapsed, 15) # Ochrana dělení nulou, min 15 min
        
        lambda_live_home = home_xg * time_scaling_factor
        lambda_live_away = away_xg * time_scaling_factor
        
        # Momentum Factor (Pressure Index bonus)
        # Pokud je PI > 40, přidáme malý bonus k očekávaným gólům
        if home_pi > 40: lambda_live_home += 0.2
        if away_pi > 40: lambda_live_away += 0.2

        # 3. Game State Adjustment
        # Zjednodušená logika podle skóre
        home_multiplier = 1.0
        away_multiplier = 1.0
        
        score_diff = current_home_goals - current_away_goals
        
        if score_diff == 0: # Remíza
            home_multiplier, away_multiplier = 1.1, 1.1
        elif score_diff == -1: # Domácí prohrávají o 1
            home_multiplier, away_multiplier = 1.35, 0.9
        elif score_diff == 1: # Hosté prohrávají o 1
            home_multiplier, away_multiplier = 0.9, 1.35
        elif abs(score_diff) >= 3: # Blowout
            home_multiplier, away_multiplier = 0.6, 0.6
            
        # Red Card penalty
        if has_red_card_home: home_multiplier *= 0.55
        if has_red_card_away: away_multiplier *= 0.55

        # 4. Final Calculation (Weighted Average)
        # Váha se posouvá směrem k Live datům s přibývajícím časem
        weight_live = min(elapsed / 90.0 + 0.2, 0.8) 
        weight_prior = 1.0 - weight_live
        
        pred_home_final = ( (lambda_prior_match/2 * weight_prior) + (lambda_live_home * weight_live) ) * home_multiplier
        pred_away_final = ( (lambda_prior_match/2 * weight_prior) + (lambda_live_away * weight_live) ) * away_multiplier
        
        # Predikce zbývajících gólů (Total Predicted - Current Goals)
        # Musíme zajistit, že predikce neklesne pod aktuální skóre
        final_home = max(current_home_goals, pred_home_final)
        final_away = max(current_away_goals, pred_away_final)
        
        return round(final_home + final_away, 2)

# --- UI LOGIKA ---

st.title("⚽ AI Football Predictor: HT Strategy Engine")
st.markdown("""
Tento nástroj analyzuje **živá data** (střely, momentum, xG) a počítá pravděpodobný konečný počet gólů.
*Zaměřeno na strategii sázení v poločase (Over/Under).*
""")

# Sidebar API Key
api_key = st.sidebar.text_input("Zadej RapidAPI Key (API-Football)", type="password")
st.sidebar.markdown("Získejte klíč zdarma na [RapidAPI](https://rapidapi.com/api-sports/api/api-football).")

if api_key:
    engine = FootballDataEngine(api_key)
    
    if st.button("Načíst/Aktualizovat LIVE zápasy"):
        with st.spinner("Stahuji živá data a počítám metriky..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.warning("Žádné živé zápasy (1H, HT, 2H) nenalezeny nebo chyba API.")
            else:
                match_data = []
                
                # Progress bar pro načítání detailů (aby user viděl, že se něco děje)
                progress_bar = st.progress(0)
                
                for idx, f in enumerate(fixtures):
                    fid = f['fixture']['id']
                    home_name = f['teams']['home']['name']
                    away_name = f['teams']['away']['name']
                    home_id = f['teams']['home']['id']
                    away_id = f['teams']['away']['id']
                    status = f['fixture']['status']['short']
                    elapsed = f['fixture']['status']['elapsed']
                    
                    # Score
                    goals_home = f['goals']['home'] if f['goals']['home'] is not None else 0
                    goals_away = f['goals']['away'] if f['goals']['away'] is not None else 0
                    
                    # Fetch Stats & Events (Rate limit warning: Free plan is 10/min, Pro is better)
                    # V reálné produkci by se zde měla použít cache nebo batch request, pokud API dovolí.
                    # Pro demo fetchujeme jeden po druhém.
                    stats_raw = engine.get_fixture_stats(fid)
                    events_raw = engine.get_fixture_events(fid)
                    
                    # Parse Stats
                    stats_home = []
                    stats_away = []
                    if len(stats_raw) == 2:
                        if stats_raw[0]['team']['id'] == home_id:
                            stats_home = stats_raw[0]['statistics']
                            stats_away = stats_raw[1]['statistics']
                        else:
                            stats_home = stats_raw[1]['statistics']
                            stats_away = stats_raw[0]['statistics']
                    
                    # Check Red Cards
                    red_home = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == home_id for e in events_raw)
                    red_away = any(e['type'] == 'Card' and e['detail'] == 'Red Card' and e['team']['id'] == away_id for e in events_raw)
                    
                    # Calculations
                    analyzer = MatchAnalyzer()
                    
                    xg_home = analyzer.calculate_proxy_xg(stats_home, events_raw, home_id)
                    xg_away = analyzer.calculate_proxy_xg(stats_away, events_raw, away_id)
                    
                    pi_home = analyzer.calculate_pressure_index(stats_home)
                    pi_away = analyzer.calculate_pressure_index(stats_away)
                    
                    # Luck Factor (Goals - xG). Positive = Lucky/Clinical, Negative = Unlucky/Wasteful
                    luck_home = goals_home - xg_home
                    luck_away = goals_away - xg_away
                    
                    # Total Predicted Goals
                    pred_total = analyzer.predict_goals(
                        goals_home, goals_away, xg_home, xg_away, pi_home, pi_away, 
                        elapsed if elapsed else 45, red_home, red_away
                    )
                    
                    # Signals
                    signal = "No Signal"
                    total_pi = pi_home + pi_away
                    total_xg = xg_home + xg_away
                    
                    # Signal Logic (podle bodu 4)
                    # 1. OVER 0.5 2H (Upraveno pro total match goals)
                    if goals_home + goals_away == 0 and total_pi > 80 and total_xg > 1.5 and elapsed >= 40:
                        signal = "🔥 OVER (High Pressure)"
                    # 2. Late Goal Favorite
                    elif (goals_home == 0 and goals_away == 1 and pi_home > pi_away * 2) or \
                         (goals_away == 0 and goals_home == 1 and pi_away > pi_home * 2):
                        signal = "⚡ Late Goal Fav"
                    # 3. Dead Game
                    sog_total = MatchAnalyzer.safe_get(stats_home, "Shots on Goal") + MatchAnalyzer.safe_get(stats_away, "Shots on Goal")
                    da_total = MatchAnalyzer.safe_get(stats_home, "Dangerous Attacks") + MatchAnalyzer.safe_get(stats_away, "Dangerous Attacks")
                    if sog_total < 2 and da_total < 30 and elapsed > 30:
                        signal = "❄️ UNDER (Dead Game)"

                    match_data.append({
                        "Fixture ID": fid,
                        "Čas": f"{elapsed}'",
                        "Domácí": home_name,
                        "Skóre": f"{goals_home} - {goals_away}",
                        "Hosté": away_name,
                        "xG (H-A)": f"{xg_home} - {xg_away}",
                        "PI (H-A)": f"{pi_home} - {pi_away}",
                        "Predikce Gólů": pred_total,
                        "Signal": signal,
                        # Hidden data for detail view
                        "_stats_home": stats_home,
                        "_stats_away": stats_away,
                        "_xg_home": xg_home,
                        "_xg_away": xg_away,
                        "_pi_home": pi_home,
                        "_pi_away": pi_away,
                        "_luck_home": luck_home,
                        "_luck_away": luck_away
                    })
                    
                    # Update progress
                    progress_bar.progress((idx + 1) / len(fixtures))

                progress_bar.empty()
                
                # --- ZOBRAZENÍ TABULKY ---
                df = pd.DataFrame(match_data)
                
                # Zvýraznění signálů
                def highlight_signal(val):
                    color = ''
                    if '🔥' in val or '⚡' in val: color = 'background-color: #d4edda; color: #155724; font-weight: bold'
                    elif '❄️' in val: color = 'background-color: #f8d7da; color: #721c24; font-weight: bold'
                    return color

                st.subheader(f"Nalezeno {len(df)} aktivních zápasů")
                
                # Main overview table
                st.dataframe(
                    df[["Čas", "Domácí", "Skóre", "Hosté", "Predikce Gólů", "Signal", "xG (H-A)", "PI (H-A)"]]
                    .style.map(highlight_signal, subset=['Signal']),
                    use_container_width=True
                )

                # --- DETAILNÍ POHLED ---
                st.markdown("---")
                st.subheader("📊 Detailní Analýza Zápasu")
                
                selected_match_id = st.selectbox("Vyber zápas pro detailní metriky:", df['Fixture ID'].values, format_func=lambda x: f"{df[df['Fixture ID']==x]['Domácí'].values[0]} vs {df[df['Fixture ID']==x]['Hosté'].values[0]}")
                
                if selected_match_id:
                    row = df[df['Fixture ID'] == selected_match_id].iloc[0]
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Domácí xG Proxy", row['_xg_home'], delta=f"{row['_luck_home']:.2f} Luck")
                        st.metric("Pressure Index (Home)", row['_pi_home'])
                        da_h = MatchAnalyzer.safe_get(row['_stats_home'], "Dangerous Attacks")
                        st.caption(f"Dangerous Attacks: {da_h}")

                    with col2:
                        st.markdown(f"<h3 style='text-align: center'>{row['Skóre']}</h3>", unsafe_allow_html=True)
                        st.markdown(f"<div style='text-align: center'>{row['Čas']}</div>", unsafe_allow_html=True)
                        
                        # Relative Strength Bar
                        total_pi_local = row['_pi_home'] + row['_pi_away']
                        if total_pi_local > 0:
                            home_str = row['_pi_home'] / total_pi_local
                            st.write("Momentum Balance:")
                            st.progress(home_str)
                            st.caption("Left: Home | Right: Away")
                        
                        st.metric("Predikovaný Total Gólů", row['Predikce Gólů'])

                    with col3:
                        st.metric("Hosté xG Proxy", row['_xg_away'], delta=f"{row['_luck_away']:.2f} Luck")
                        st.metric("Pressure Index (Away)", row['_pi_away'])
                        da_a = MatchAnalyzer.safe_get(row['_stats_away'], "Dangerous Attacks")
                        st.caption(f"Dangerous Attacks: {da_a}")
                    
                    # Shots Chart
                    st.write("#### Střelecká Aktivita")
                    shots_data = pd.DataFrame({
                        "Metric": ["Shots on Goal", "Shots off Goal", "Shots Inside Box"],
                        "Home": [
                            MatchAnalyzer.safe_get(row['_stats_home'], "Shots on Goal"),
                            MatchAnalyzer.safe_get(row['_stats_home'], "Shots off Goal"),
                            MatchAnalyzer.safe_get(row['_stats_home'], "Shots insidebox")
                        ],
                        "Away": [
                            MatchAnalyzer.safe_get(row['_stats_away'], "Shots on Goal"),
                            MatchAnalyzer.safe_get(row['_stats_away'], "Shots off Goal"),
                            MatchAnalyzer.safe_get(row['_stats_away'], "Shots insidebox")
                        ]
                    })
                    st.bar_chart(shots_data.set_index("Metric"))

else:
    st.info("👈 Pro začátek zadej svůj API Key v postranním panelu.")
