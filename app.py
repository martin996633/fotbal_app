import streamlit as st
import requests
import pandas as pd
import numpy as np

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Ultimate Football Analyzer",
    page_icon="⚽",
    layout="wide"
)

# --- DEFINICE TOP LIG (ID podle API-Football) ---
# 39: PL, 140: LaLiga, 78: Bundesliga, 135: Serie A, 61: Ligue 1, 2: LM, 3: EL
TARGET_LEAGUES = [39, 140, 78, 135, 61, 2, 3]

# --- DATA ENGINE ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {"x-apisports-key": self.api_key}
        
        # Inicializace cache pro tabulky lig (aby se nestahovaly pořád dokola)
        if 'standings_cache' not in st.session_state:
            st.session_state['standings_cache'] = {}

    def get_live_fixtures(self):
        """Stáhne zápasy a vyfiltruje pouze TOP ligy."""
        url = f"{self.base_url}/fixtures"
        try:
            response = requests.get(url, headers=self.headers, params={"live": "all"})
            data = response.json()
            fixtures = []
            if 'response' in data:
                for item in data['response']:
                    # Filtr: Status (1H, HT, 2H) A zároveň Top Liga
                    if item['fixture']['status']['short'] in ['1H', 'HT', '2H'] and \
                       item['league']['id'] in TARGET_LEAGUES:
                        fixtures.append(item)
            return fixtures
        except Exception as e:
            st.error(f"Chyba API (Fixtures): {e}")
            return []

    def get_standings_rank(self, league_id, season, team_id):
        """
        Získá pozici týmu v tabulce. 
        Robustní řešení, které prochází všechny skupiny (řeší problém Ligy mistrů).
        """
        cache_key = f"{league_id}_{season}"
        
        # 1. Pokud nemáme v cache, stáhneme
        if cache_key not in st.session_state['standings_cache']:
            url = f"{self.base_url}/standings"
            params = {"league": league_id, "season": season}
            
            try:
                resp = requests.get(url, headers=self.headers, params=params).json()
                rank_map = {}
                
                if resp.get('response'):
                    # API vrací standings jako list listů (groups)
                    # Musíme projít všechny skupiny, abychom našli tým
                    standings_data = resp['response'][0]['league']['standings']
                    for group in standings_data:
                        for row in group:
                            t_id = row['team']['id']
                            rank_map[t_id] = row['rank']
                    
                    st.session_state['standings_cache'][cache_key] = rank_map
                else:
                    st.session_state['standings_cache'][cache_key] = {}
            except Exception as e:
                return "?"

        # 2. Vrátíme hodnotu z cache
        return st.session_state['standings_cache'][cache_key].get(team_id, "?")

    def get_fixture_stats(self, fixture_id):
        try:
            return requests.get(f"{self.base_url}/fixtures/statistics", headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except: return []

    def get_fixture_events(self, fixture_id):
        try:
            return requests.get(f"{self.base_url}/fixtures/events", headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except: return []

# --- ANALYTIKA (Matematické modely) ---
class MatchAnalyzer:
    @staticmethod
    def safe_get(stats_list, type_name):
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        return float(val.replace('%', '')) if isinstance(val, str) and '%' in val else float(val) if val else 0

    @staticmethod
    def calculate_proxy_xg(stats, events, team_id):
        """Vypočítá odhadované xG."""
        shots_in = MatchAnalyzer.safe_get(stats, "Shots insidebox")
        shots_out = MatchAnalyzer.safe_get(stats, "Shots outsidebox")
        sog = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        # Penaltu počítáme jako 0.79 xG
        penalties = sum(1 for e in events if e['type']=='Goal' and e['detail']=='Penalty' and e['team']['id']==team_id)
        
        return round((shots_in * 0.13) + (shots_out * 0.03) + (sog * 0.15) + (penalties * 0.79), 2)

    @staticmethod
    def calculate_pressure_index(stats):
        """Vypočítá Momentum (Pressure Index)."""
        da = MatchAnalyzer.safe_get(stats, "Dangerous Attacks")
        corn = MatchAnalyzer.safe_get(stats, "Corner Kicks")
        sog = MatchAnalyzer.safe_get(stats, "Shots on Goal")
        poss = MatchAnalyzer.safe_get(stats, "Ball Possession")
        return round((da * 1) + (corn * 3) + (sog * 5) + (max(0, poss-50) * 0.5), 1)

    @staticmethod
    def predict_goals(cur_h, cur_a, xg_h, xg_a, pi_h, pi_a, elapsed, red_h, red_a):
        """Bayesian Poisson Model pro predikci."""
        lambda_prior = 2.8 # Průměr gólů v top ligách
        scale = 90 / max(elapsed, 15)
        
        l_live_h = xg_h * scale + (0.25 if pi_h > 45 else 0)
        l_live_a = xg_a * scale + (0.25 if pi_a > 45 else 0)
        
        # Game State Multipliers
        mult_h, mult_a = 1.0, 1.0
        diff = cur_h - cur_a
        
        if diff == 0: mult_h, mult_a = 1.1, 1.1
        elif diff == -1: mult_h, mult_a = 1.35, 0.9
        elif diff == 1: mult_h, mult_a = 0.9, 1.35
        elif abs(diff) >= 3: mult_h, mult_a = 0.6, 0.6
        
        if red_h: mult_h *= 0.55
        if red_a: mult_a *= 0.55
        
        w_live = min(elapsed/90.0 + 0.2, 0.8)
        
        final_h = ((lambda_prior/2 * (1-w_live)) + (l_live_h * w_live)) * mult_h
        final_a = ((lambda_prior/2 * (1-w_live)) + (l_live_a * w_live)) * mult_a
        
        return round(max(cur_h, final_h) + max(cur_a, final_a), 2)

# --- UI APKY ---
st.title("⚽ Ultimate Football Analyzer")
st.markdown("**Top 5 Ligy** | **Live Data** | **Rankings & Predikce**")

# API Key Logic
api_key = st.secrets.get("FOOTBALL_API_KEY") or st.sidebar.text_input("Zadej API Key", type="password")

if api_key:
    engine = FootballDataEngine(api_key)
    
    if st.button("🚀 NAČÍST DATA", type="primary"):
        with st.spinner("Analyzuji zápasy v Top ligách..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.warning("Žádné živé zápasy v Top 5 ligách (Premier League, La Liga, Serie A, Bundesliga, Ligue 1, LM).")
            else:
                data = []
                prog = st.progress(0)
                
                for i, f in enumerate(fixtures):
                    fid = f['fixture']['id']
                    lid = f['league']['id']
                    season = f['league']['season']
                    elapsed = f['fixture']['status']['elapsed'] or 0
                    
                    # 1. TABULKA (RANK)
                    rank_h = engine.get_standings_rank(lid, season, f['teams']['home']['id'])
                    rank_a = engine.get_standings_rank(lid, season, f['teams']['away']['id'])
                    
                    # 2. STATISTIKY
                    stats_raw = engine.get_fixture_stats(fid)
                    events_raw = engine.get_fixture_events(fid)
                    
                    sh, sa = [], []
                    has_stats = False
                    if stats_raw and len(stats_raw)==2:
                        has_stats = True
                        if stats_raw[0]['team']['id'] == f['teams']['home']['id']:
                            sh, sa = stats_raw[0]['statistics'], stats_raw[1]['statistics']
                        else:
                            sh, sa = stats_raw[1]['statistics'], stats_raw[0]['statistics']
                            
                    # 3. VÝPOČTY
                    analyzer = MatchAnalyzer()
                    m = {
                        'xg_h': 0, 'xg_a': 0, 'pi_h': 0, 'pi_a': 0, 
                        'sog_h': 0, 'sog_a': 0, 'tot_h': 0, 'tot_a': 0, 
                        'pred': 0
                    }
                    signal = ""
                    
                    if has_stats:
                        m['xg_h'] = analyzer.calculate_proxy_xg(sh, events_raw, f['teams']['home']['id'])
                        m['xg_a'] = analyzer.calculate_proxy_xg(sa, events_raw, f['teams']['away']['id'])
                        m['pi_h'] = analyzer.calculate_pressure_index(sh)
                        m['pi_a'] = analyzer.calculate_pressure_index(sa)
                        m['sog_h'] = int(analyzer.safe_get(sh, "Shots on Goal"))
                        m['sog_a'] = int(analyzer.safe_get(sa, "Shots on Goal"))
                        m['tot_h'] = int(analyzer.safe_get(sh, "Total Shots"))
                        m['tot_a'] = int(analyzer.safe_get(sa, "Total Shots"))
                        
                        red_h = any(e['type']=='Card' and e['detail']=='Red Card' and e['team']['id']==f['teams']['home']['id'] for e in events_raw)
                        red_a = any(e['type']=='Card' and e['detail']=='Red Card' and e['team']['id']==f['teams']['away']['id'] for e in events_raw)
                        
                        m['pred'] = analyzer.predict_goals(
                            f['goals']['home'] or 0, f['goals']['away'] or 0,
                            m['xg_h'], m['xg_a'], m['pi_h'], m['pi_a'],
                            elapsed, red_h, red_a
                        )
                        
                        # SIGNÁLY
                        gh, ga = f['goals']['home'] or 0, f['goals']['away'] or 0
                        
                        # A) OVER Signál
                        if (gh+ga == 0) and (m['pi_h']+m['pi_a'] > 80) and (m['xg_h']+m['xg_a'] > 1.5) and elapsed > 35:
                            signal = "🔥 OVER"
                        
                        # B) Trápící se favorit (Rank Diff > 8 a Favorit nevyhrává)
                        # Pokud je rank číslo, ne otazník
                        if isinstance(rank_h, int) and isinstance(rank_a, int):
                            if (rank_h <= 5 and rank_a >= 13 and gh <= ga):
                                signal = "⚠️ FAV TRÁPÍ"
                            elif (rank_a <= 5 and rank_h >= 13 and ga <= gh):
                                signal = "⚠️ FAV TRÁPÍ"

                        # C) Dead Game
                        if (m['sog_h']+m['sog_a'] < 2) and elapsed > 30:
                            signal = "💤 DEAD"

                    # 4. DATA PRO TABULKU
                    data.append({
                        "fid": fid,
                        "Time": f"{elapsed}'",
                        "League": f['league']['name'],
                        "Home": f['teams']['home']['name'],
                        "R_H": f"({rank_h}.)",
                        "Score": f"{f['goals']['home']} - {f['goals']['away']}",
                        "Away": f['teams']['away']['name'],
                        "R_A": f"({rank_a}.)",
                        "SoG": f"{m['sog_h']} - {m['sog_a']}",
                        "Shots": f"{m['tot_h']} - {m['tot_a']}",
                        "Pred": m['pred'],
                        "Signal": signal,
                        "xG": f"{m['xg_h']} - {m['xg_a']}",
                        "PI": f"{m['pi_h']} - {m['pi_a']}",
                        "_raw": {'sh': sh, 'sa': sa, 'm': m, 'gh': f['goals']['home'], 'ga': f['goals']['away']}
                    })
                    prog.progress((i+1)/len(fixtures))
                
                prog.empty()
                st.session_state['match_data'] = pd.DataFrame(data)

    # --- ZOBRAZENÍ TABULKY ---
    if 'match_data' in st.session_state and not st.session_state['match_data'].empty:
        df = st.session_state['match_data']
        
        def highlight_signal(val):
            if '🔥' in val: return 'background-color: #d4edda; color: #155724; font-weight: bold'
            if '⚠️' in val: return 'background-color: #fff3cd; color: #856404; font-weight: bold'
            if '💤' in val: return 'background-color: #f8d7da; color: #721c24'
            return ''

        st.subheader(f"Nalezeno {len(df)} zápasů")
        
        # HLAVNÍ TABULKA
        st.dataframe(
            df[[
                "Time", "League", "Home", "R_H", "Score", "R_A", "Away", 
                "SoG", "Shots", "Pred", "Signal", "xG", "PI"
            ]].style.map(highlight_signal, subset=['Signal']),
            use_container_width=True,
            column_config={
                "R_H": st.column_config.TextColumn("Rank H", width="small"),
                "R_A": st.column_config.TextColumn("Rank A", width="small"),
                "SoG": st.column_config.TextColumn("On Target", help="Střely na bránu (Domácí - Hosté)"),
                "Shots": st.column_config.TextColumn("Total Shots", help="Celkem střel"),
                "Pred": st.column_config.NumberColumn("Predikce", format="%.2f")
            }
        )
        
        st.markdown("---")
        
        # --- DETAIL ZÁPASU ---
        st.subheader("🔍 Detailní Data")
        
        # Výběr zápasu
        match_options = df['fid'].values
        match_labels = [f"{row['Home']} vs {row['Away']}" for i, row in df.iterrows()]
        
        selected_fid = st.selectbox("Vyber zápas:", match_options, format_func=lambda x: match_labels[np.where(match_options == x)[0][0]])
        
        if selected_fid:
            row = df[df['fid'] == selected_fid].iloc[0]
            m = row['_raw']['m']
            sh = row['_raw']['sh']
            sa = row['_raw']['sa']
            
            # Sloupce metrik
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Domácí xG", m['xg_h'], delta=f"{(row['_raw']['gh'] or 0) - m['xg_h']:.2f} Luck")
                st.metric("Pressure Index (H)", m['pi_h'])
            with c2:
                st.markdown(f"<h1 style='text-align: center'>{row['Score']}</h1>", unsafe_allow_html=True)
                st.metric("Očekávaný konečný počet gólů", m['pred'])
            with c3:
                st.metric("Hosté xG", m['xg_a'], delta=f"{(row['_raw']['ga'] or 0) - m['xg_a']:.2f} Luck")
                st.metric("Pressure Index (A)", m['pi_a'])
            
            # Graf Střel
            chart_data = pd.DataFrame({
                "Typ": ["Na Bránu", "Mimo Bránu", "Z Vápna", "Rohy"],
                "Domácí": [
                    m['sog_h'], 
                    MatchAnalyzer.safe_get(sh, "Shots off Goal"),
                    MatchAnalyzer.safe_get(sh, "Shots insidebox"),
                    MatchAnalyzer.safe_get(sh, "Corner Kicks")
                ],
                "Hosté": [
                    m['sog_a'], 
                    MatchAnalyzer.safe_get(sa, "Shots off Goal"),
                    MatchAnalyzer.safe_get(sa, "Shots insidebox"),
                    MatchAnalyzer.safe_get(sa, "Corner Kicks")
                ]
            }).set_index("Typ")
            
            st.bar_chart(chart_data)

else:
    st.info("👈 Zadej API Key pro spuštění.")
