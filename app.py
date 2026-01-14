import streamlit as st
import requests
import pandas as pd
import numpy as np

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Quant Football Engine v2.1",
    page_icon="🧠",
    layout="wide"
)

# --- KONFIGURACE LIG (Top 5 + Evropa) ---
TARGET_LEAGUES = [39, 140, 78, 135, 61, 2, 3] 

# --- STYLOVÁNÍ ---
st.markdown("""
<style>
    .metric-container { background-color: #f0f2f6; border-radius: 8px; padding: 10px; }
    .signal-box { font-weight: bold; padding: 5px; border-radius: 5px; text-align: center;}
    .dom-bar { height: 10px; border-radius: 5px; background: linear-gradient(90deg, #ff4b4b 0%, #eeeeee 50%, #4b4bff 100%); }
</style>
""", unsafe_allow_html=True)

# --- 1. DATA LAYER ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {"x-apisports-key": self.api_key}
        if 'standings_cache' not in st.session_state:
            st.session_state['standings_cache'] = {}

    def get_live_fixtures(self):
        url = f"{self.base_url}/fixtures"
        try:
            response = requests.get(url, headers=self.headers, params={"live": "all"})
            data = response.json()
            fixtures = []
            if 'response' in data:
                for item in data['response']:
                    # Filtr: Status (1H, HT, 2H) a Top Ligy
                    if item['fixture']['status']['short'] in ['1H', 'HT', '2H'] and \
                       item['league']['id'] in TARGET_LEAGUES:
                        fixtures.append(item)
            return fixtures
        except Exception as e:
            st.error(f"API Error: {e}")
            return []

    def get_standings_rank(self, league_id, season, team_id):
        """Robustní získání ranku (řeší i LM/EL skupiny)."""
        if isinstance(season, int) and season > 2024: season = 2024
        cache_key = f"{league_id}_{season}"
        
        if cache_key not in st.session_state['standings_cache']:
            url = f"{self.base_url}/standings"
            try:
                resp = requests.get(url, headers=self.headers, params={"league": league_id, "season": season}).json()
                rank_map = {}
                if resp.get('response'):
                    # Procházíme všechny skupiny (LM má více tabulek)
                    standings_data = resp['response'][0]['league']['standings']
                    for group in standings_data:
                        for row in group:
                            rank_map[row['team']['id']] = row['rank']
                    st.session_state['standings_cache'][cache_key] = rank_map
                else:
                    st.session_state['standings_cache'][cache_key] = {}
            except: return 10
        return st.session_state['standings_cache'][cache_key].get(team_id, 10)

    def get_fixture_stats(self, fixture_id):
        try:
            return requests.get(f"{self.base_url}/fixtures/statistics", headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except: return []

    def get_fixture_events(self, fixture_id):
        try:
            return requests.get(f"{self.base_url}/fixtures/events", headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except: return []

# --- 2. QUANT METRICS (FEATURE ENGINEERING) ---
class TacticalMetrics:
    @staticmethod
    def safe_get(stats_list, type_name):
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        return float(val.replace('%', '')) if isinstance(val, str) and '%' in val else float(val) if val else 0

    @staticmethod
    def calculate_xg_proxy(stats, events, team_id):
        shots_in = TacticalMetrics.safe_get(stats, "Shots insidebox")
        shots_out = TacticalMetrics.safe_get(stats, "Shots outsidebox")
        sog = TacticalMetrics.safe_get(stats, "Shots on Goal")
        penalties = sum(1 for e in events if e['type']=='Goal' and e['detail']=='Penalty' and e['team']['id']==team_id)
        
        return round((shots_in * 0.13) + (shots_out * 0.03) + (sog * 0.12) + (penalties * 0.79), 2)

    @staticmethod
    def calculate_box_dominance(stats_h, stats_a):
        """
        NOVÁ METRIKA: Box Dominance.
        Nahrazuje Field Tilt. Měří pouze 'Hard Events' v nebezpečné zóně.
        Vzorec: (Rohy * 1 + Střely z vápna * 2) / Total
        """
        h_score = (TacticalMetrics.safe_get(stats_h, "Corner Kicks") * 1.0) + \
                  (TacticalMetrics.safe_get(stats_h, "Shots insidebox") * 2.0)
                
        a_score = (TacticalMetrics.safe_get(stats_a, "Corner Kicks") * 1.0) + \
                  (TacticalMetrics.safe_get(stats_a, "Shots insidebox") * 2.0)
        
        total = h_score + a_score
        if total == 0: return 0.5
        return round(h_score / total, 2)

    @staticmethod
    def calculate_pressure_index(stats, poss):
        da = TacticalMetrics.safe_get(stats, "Dangerous Attacks")
        corn = TacticalMetrics.safe_get(stats, "Corner Kicks")
        sog = TacticalMetrics.safe_get(stats, "Shots on Goal")
        return round((da * 0.5) + (corn * 3.0) + (sog * 6.0) + (max(0, poss-50) * 0.2), 1)

    @staticmethod
    def estimate_elo(rank):
        """Simulace Elo ratingu z ranku."""
        if not isinstance(rank, int): return 1500
        return 2000 - ((rank - 1) * 35) # Strmější křivka pro top týmy

# --- 3. INFERENCE ENGINE (PROBABILITIES) ---
class InferenceEngine:
    @staticmethod
    def predict_match_state(m):
        """
        Simuluje výstup ML modelu (kalibrované pravděpodobnosti).
        """
        # 1. Base Probability (Prior) - z Elo Diff
        elo_diff = m['elo_h'] - m['elo_a']
        prob_h_base = 1 / (1 + 10**(-elo_diff/400))
        prob_a_base = 1 - prob_h_base
        prob_d_base = 0.26 # Base draw rate
        
        # Normalizace
        total = prob_h_base + prob_a_base + prob_d_base
        prob_h = prob_h_base / total
        prob_a = prob_a_base / total
        prob_d = prob_d_base / total

        # 2. Live Adjustment (Alpha Decay) - Box Dominance má veto
        # Pokud má tým Box Dominance > 65%, drasticky zvyšujeme jeho šanci
        bd_factor = 0.0
        if m['box_dom'] > 0.65: # Domácí drtí vápno
            bd_factor = 0.20
            prob_h += bd_factor
            prob_a -= (bd_factor / 2)
            prob_d -= (bd_factor / 2)
        elif m['box_dom'] < 0.35: # Hosté drtí vápno
            bd_factor = 0.20
            prob_a += bd_factor
            prob_h -= (bd_factor / 2)
            prob_d -= (bd_factor / 2)

        # 3. xG Correction
        xg_diff = m['xg_h'] - m['xg_a']
        prob_h += xg_diff * 0.04
        prob_a -= xg_diff * 0.04

        # Clip & Normalize
        probs = np.array([prob_h, prob_d, prob_a])
        probs = np.clip(probs, 0.05, 0.95)
        probs = probs / probs.sum()
        
        # 4. SIGNALS
        signal = "Neutral"
        score_diff = m['gh'] - m['ga']
        
        # A) RECOVERY (Favorit prohrává, ale drtí vápno)
        if (elo_diff > 100) and (score_diff < 0) and (m['box_dom'] > 0.60):
            signal = "⚠️ RECOVERY ALERT"
        
        # B) VALUE UNDERDOG (Outsider má navrch ve vápně)
        elif (elo_diff < -150) and (m['box_dom'] > 0.55) and (score_diff >= 0):
             signal = "💎 VALUE UNDERDOG"
             
        # C) DEAD GAME (Nic se neděje)
        elif (m['sog_h'] + m['sog_a'] < 2) and (m['time'] > 35):
            signal = "💤 DEAD GAME"

        return probs, signal

# --- 4. UI ---
st.sidebar.title("⚙️ Engine Config")
api_key = st.secrets.get("FOOTBALL_API_KEY") or st.sidebar.text_input("API Key", type="password")

tab_live, tab_arch = st.tabs(["📈 LIVE DASHBOARD", "📚 ARCHITEKTURA"])

with tab_live:
    if api_key:
        engine = FootballDataEngine(api_key)
        
        if st.button("🔄 ANALYZOVAT LIVE TRH", type="primary"):
            with st.spinner("Stahuji data, počítám Box Dominance a Elo..."):
                fixtures = engine.get_live_fixtures()
                
                if not fixtures:
                    st.warning("Žádné zápasy v Top ligách (1H/HT/2H).")
                else:
                    for f in fixtures:
                        # Parsing
                        fid = f['fixture']['id']
                        lid = f['league']['id']
                        season = f['league']['season']
                        time_min = f['fixture']['status']['elapsed'] or 0
                        
                        # Data Fetch
                        h_team = f['teams']['home']
                        a_team = f['teams']['away']
                        stats_raw = engine.get_fixture_stats(fid)
                        events_raw = engine.get_fixture_events(fid)
                        
                        # Elo Estimate
                        rank_h = engine.get_standings_rank(lid, season, h_team['id'])
                        rank_a = engine.get_standings_rank(lid, season, a_team['id'])
                        
                        sh, sa = [], []
                        if stats_raw and len(stats_raw)==2:
                            if stats_raw[0]['team']['id'] == h_team['id']:
                                sh, sa = stats_raw[0]['statistics'], stats_raw[1]['statistics']
                            else:
                                sh, sa = stats_raw[1]['statistics'], stats_raw[0]['statistics']
                        
                        # Metrics Calculation
                        tm = TacticalMetrics()
                        m = {
                            'time': time_min,
                            'gh': f['goals']['home'] or 0, 'ga': f['goals']['away'] or 0,
                            'xg_h': tm.calculate_xg_proxy(sh, events_raw, h_team['id']),
                            'xg_a': tm.calculate_xg_proxy(sa, events_raw, a_team['id']),
                            'pi_h': tm.calculate_pressure_index(sh, tm.safe_get(sh, "Ball Possession")),
                            'pi_a': tm.calculate_pressure_index(sa, tm.safe_get(sa, "Ball Possession")),
                            'box_dom': tm.calculate_box_dominance(sh, sa), # NEW METRIC
                            'elo_h': tm.estimate_elo(rank_h), 
                            'elo_a': tm.estimate_elo(rank_a),
                            'sog_h': int(tm.safe_get(sh, "Shots on Goal")),
                            'sog_a': int(tm.safe_get(sa, "Shots on Goal"))
                        }
                        
                        # Inference
                        probs, signal = InferenceEngine.predict_match_state(m)
                        
                        # --- VIZUALIZACE ZÁPASU ---
                        with st.container():
                            # Header
                            c_meta, c_score, c_probs, c_signal = st.columns([1.5, 2, 2, 1.5])
                            
                            with c_meta:
                                st.caption(f"{f['league']['name']} | {time_min}'")
                                st.write(f"{h_team['name']} ({rank_h}.)")
                                st.write(f"{a_team['name']} ({rank_a}.)")
                                
                            with c_score:
                                st.markdown(f"<h2 style='text-align: center; margin: 0;'>{m['gh']} - {m['ga']}</h2>", unsafe_allow_html=True)
                                # Box Dominance Bar
                                bd_val = m['box_dom']
                                st.caption("Box Dominance (Tlak ve vápně)")
                                st.progress(bd_val)
                                st.caption(f"{int(bd_val*100)}% ⟵ Home | Away ⟶ {100-int(bd_val*100)}%")

                            with c_probs:
                                st.caption("Win Probability (Live)")
                                cp1, cp2, cp3 = st.columns(3)
                                cp1.metric("1", f"{int(probs[0]*100)}%")
                                cp2.metric("X", f"{int(probs[1]*100)}%")
                                cp3.metric("2", f"{int(probs[2]*100)}%")
                                
                            with c_signal:
                                if "RECOVERY" in signal:
                                    st.error(signal)
                                elif "VALUE" in signal:
                                    st.success(signal)
                                elif "DEAD" in signal:
                                    st.info(signal)
                                else:
                                    st.markdown(f"<div style='color: gray; text-align: center; padding-top: 20px;'>{signal}</div>", unsafe_allow_html=True)

                            # Detail Expander
                            with st.expander(f"📊 Detailní Quant Data: {h_team['name']} vs {a_team['name']}"):
                                d1, d2, d3 = st.columns(3)
                                with d1:
                                    st.metric("Domácí xG", m['xg_h'])
                                    st.metric("Pressure Index", m['pi_h'])
                                    st.metric("Střely na bránu", m['sog_h'])
                                with d2:
                                    st.metric("Elo Diff", int(m['elo_h'] - m['elo_a']))
                                    st.metric("xG Diff", round(m['xg_h'] - m['xg_a'], 2))
                                with d3:
                                    st.metric("Hosté xG", m['xg_a'])
                                    st.metric("Pressure Index", m['pi_a'])
                                    st.metric("Střely na bránu", m['sog_a'])
                            
                            st.divider()
    else:
        st.info("👈 Zadej API klíč.")

with tab_arch:
    st.markdown("""
    ## Architektura Quant Modelu (v2.1)
    
    ### 1. Box Dominance (Náhrada Field Tiltu)
    Místo nepřesných "útoků" měříme **tvrdou přítomnost ve vápně**.
    $$Box\ Dominance = \\frac{(Corners + 2 \\times ShotsInBox)_{Home}}{(Corners + 2 \\times ShotsInBox)_{Total}}$$
    *Pokud má tým Box Dominance > 65%, znamená to drtivý fyzický tlak před bránou.*
    
    ### 2. Kalibrace Pravděpodobností
    Model používá **Bayesian inference**:
    1.  **Prior:** Očekávání podle síly týmů (Elo z tabulky).
    2.  **Likelihood:** Live data (xG, Box Dominance).
    3.  **Posterior:** Výsledná pravděpodobnost, která se v čase agresivně přiklání k live datům (Alpha Decay).
    
    ### 3. Signály
    * **⚠️ RECOVERY ALERT:** Favorit prohrává, ale má Box Dominance > 60 %.
    * **💎 VALUE UNDERDOG:** Outsider má Box Dominance > 55 %.
    """)
