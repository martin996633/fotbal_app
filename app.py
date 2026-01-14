import streamlit as st
import requests
import pandas as pd
import numpy as np

# --- KONFIGURACE STRÁNKY ---
st.set_page_config(
    page_title="Pro Football Analyzer",
    page_icon="⚽",
    layout="wide"
)

# --- DEFINICE TOP LIG ---
TARGET_LEAGUES = [39, 140, 78, 135, 61, 2, 3] # PL, LaLiga, BL, SerieA, L1, UCL, UEL

# --- DATA ENGINE ---
class FootballDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {
            "x-apisports-key": self.api_key
        }
        # Cache pro tabulky lig (aby se nestahovaly pro kazdy zapas znovu)
        if 'standings_cache' not in st.session_state:
            st.session_state['standings_cache'] = {}

    def get_live_fixtures(self):
        """Stáhne live zápasy z Top lig."""
        url = f"{self.base_url}/fixtures"
        querystring = {"live": "all"}
        try:
            response = requests.get(url, headers=self.headers, params=querystring)
            data = response.json()
            
            fixtures = []
            if 'response' in data:
                for item in data['response']:
                    # Filtr stavu a ligy
                    if item['fixture']['status']['short'] in ['1H', 'HT', '2H'] and \
                       item['league']['id'] in TARGET_LEAGUES:
                        fixtures.append(item)
            return fixtures
        except Exception as e:
            st.error(f"Chyba API: {e}")
            return []

    def get_standings_rank(self, league_id, season, team_id):
        """Zjistí pozici týmu v tabulce. Používá cache."""
        cache_key = f"{league_id}_{season}"
        
        # 1. Zkusíme najít tabulku v cache
        if cache_key not in st.session_state['standings_cache']:
            # Pokud není, stáhneme ji
            url = f"{self.base_url}/standings"
            params = {"league": league_id, "season": season}
            try:
                resp = requests.get(url, headers=self.headers, params=params).json()
                if resp['response']:
                    # Uložíme mapování {team_id: rank}
                    rank_map = {}
                    standings = resp['response'][0]['league']['standings']
                    # API vrací standings jako list listů (skupiny) nebo jeden list
                    for group in standings:
                        for team_row in group:
                            rank_map[team_row['team']['id']] = team_row['rank']
                    st.session_state['standings_cache'][cache_key] = rank_map
                else:
                    st.session_state['standings_cache'][cache_key] = {}
            except:
                return "?"

        # 2. Vrátíme pozici z cache
        return st.session_state['standings_cache'][cache_key].get(team_id, "?")

    def get_fixture_stats(self, fixture_id):
        url = f"{self.base_url}/fixtures/statistics"
        try:
            return requests.get(url, headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except:
            return []

    def get_fixture_events(self, fixture_id):
        url = f"{self.base_url}/fixtures/events"
        try:
            return requests.get(url, headers=self.headers, params={"fixture": fixture_id}).json().get('response', [])
        except:
            return []

# --- ANALYTIKA ---
class MatchAnalyzer:
    @staticmethod
    def safe_get(stats_list, type_name):
        if not stats_list: return 0
        val = next((item['value'] for item in stats_list if item['type'] == type_name), 0)
        return float(val.replace('%', '')) if isinstance(val, str) and '%' in val else float(val) if val else 0

    @staticmethod
    def calculate_metrics(stats_h, stats_a, events, h_id, a_id):
        # Pomocná funkce pro extrakci všech metrik najednou
        metrics = {}
        
        # 1. Základní střelba
        metrics['sog_h'] = MatchAnalyzer.safe_get(stats_h, "Shots on Goal")
        metrics['sog_a'] = MatchAnalyzer.safe_get(stats_a, "Shots on Goal")
        metrics['total_shots_h'] = MatchAnalyzer.safe_get(stats_h, "Total Shots")
        metrics['total_shots_a'] = MatchAnalyzer.safe_get(stats_a, "Total Shots")
        metrics['da_h'] = MatchAnalyzer.safe_get(stats_h, "Dangerous Attacks")
        metrics['da_a'] = MatchAnalyzer.safe_get(stats_a, "Dangerous Attacks")
        metrics['corners_h'] = MatchAnalyzer.safe_get(stats_h, "Corner Kicks")
        metrics['corners_a'] = MatchAnalyzer.safe_get(stats_a, "Corner Kicks")

        # 2. xG Proxy Calculation
        def calc_xg(shots_in, shots_out, sog, t_id):
            penalties = sum(1 for e in events if e['type']=='Goal' and e['detail']=='Penalty' and e['team']['id']==t_id)
            return round((shots_in * 0.13) + (shots_out * 0.03) + (sog * 0.15) + (penalties * 0.79), 2)
            
        metrics['xg_h'] = calc_xg(MatchAnalyzer.safe_get(stats_h, "Shots insidebox"), 
                                  MatchAnalyzer.safe_get(stats_h, "Shots outsidebox"), metrics['sog_h'], h_id)
        metrics['xg_a'] = calc_xg(MatchAnalyzer.safe_get(stats_a, "Shots insidebox"), 
                                  MatchAnalyzer.safe_get(stats_a, "Shots outsidebox"), metrics['sog_a'], a_id)

        # 3. Pressure Index
        def calc_pi(da, corn, sog, poss):
            return round((da * 1) + (corn * 3) + (sog * 5) + (max(0, poss-50) * 0.5), 1)
            
        metrics['pi_h'] = calc_pi(metrics['da_h'], metrics['corners_h'], metrics['sog_h'], MatchAnalyzer.safe_get(stats_h, "Ball Possession"))
        metrics['pi_a'] = calc_pi(metrics['da_a'], metrics['corners_a'], metrics['sog_a'], MatchAnalyzer.safe_get(stats_a, "Ball Possession"))

        return metrics

# --- UI LOGIKA ---
st.title("⚽ Pro Football Analyzer: Top Leagues")

# Načtení API Key
api_key = st.secrets.get("FOOTBALL_API_KEY") or st.sidebar.text_input("Zadej API Key", type="password")

if api_key:
    engine = FootballDataEngine(api_key)
    
    if st.button("🚀 Načíst data a analyzovat", type="primary"):
        with st.spinner("Stahuji zápasy, statistiky a tabulky lig..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.warning("Žádné aktivní zápasy v Top 5 ligách.")
            else:
                data_rows = []
                prog = st.progress(0)
                
                for i, f in enumerate(fixtures):
                    fid = f['fixture']['id']
                    season = f['league']['season']
                    lid = f['league']['id']
                    
                    # Týmy a ID
                    h_team = f['teams']['home']
                    a_team = f['teams']['away']
                    
                    # 1. Získat postavení v tabulce (Relative Strength)
                    rank_h = engine.get_standings_rank(lid, season, h_team['id'])
                    rank_a = engine.get_standings_rank(lid, season, a_team['id'])
                    
                    # 2. Statistiky
                    stats = engine.get_fixture_stats(fid)
                    events = engine.get_fixture_events(fid)
                    
                    h_stats, a_stats = [], []
                    has_stats = False
                    if stats and len(stats) == 2:
                        has_stats = True
                        if stats[0]['team']['id'] == h_team['id']:
                            h_stats, a_stats = stats[0]['statistics'], stats[1]['statistics']
                        else:
                            h_stats, a_stats = stats[1]['statistics'], stats[0]['statistics']
                    
                    # 3. Analýza
                    analyzer = MatchAnalyzer()
                    m = analyzer.calculate_metrics(h_stats, a_stats, events, h_team['id'], a_team['id'])
                    
                    # 4. Signály a Logika
                    signal = ""
                    
                    # Favorit v problémech (Pokud je tým v Top 5 a hraje proti týmu pod 15. místem a nevyhrává)
                    is_fav_h = isinstance(rank_h, int) and rank_h <= 5
                    is_dog_a = isinstance(rank_a, int) and rank_a >= 15
                    score_h, score_a = f['goals']['home'] or 0, f['goals']['away'] or 0
                    
                    # Logika signálů
                    if has_stats:
                        # OVER Signál
                        if (score_h + score_a == 0) and (m['pi_h'] + m['pi_a'] > 80) and (m['xg_h'] + m['xg_a'] > 1.5):
                            signal = "🔥 OVER POTENTIAL"
                        
                        # Favorit Losing
                        if (is_fav_h and score_h <= score_a) and (m['pi_h'] > m['pi_a']*1.5):
                            signal = "⚠️ FAVORIT TRÁPÍ"
                        elif (isinstance(rank_a, int) and rank_a <= 5 and score_a <= score_h) and (m['pi_a'] > m['pi_h']*1.5):
                            signal = "⚠️ FAVORIT TRÁPÍ"
                            
                        # Dead Game
                        if (m['sog_h'] + m['sog_a'] < 2) and (f['fixture']['status']['elapsed'] > 30):
                            signal = "💤 DEAD GAME"

                    # Formatovani radku
                    data_rows.append({
                        "League": f['league']['name'],
                        "Time": f"{f['fixture']['status']['elapsed']}'",
                        "Home": h_team['name'],
                        "Tabulka": f"({rank_h}.) vs ({rank_a}.)", # NOVÉ: Pozice v lize
                        "Score": f"{score_h} - {score_a}",
                        "Away": a_team['name'],
                        "SoG": f"{int(m['sog_h'])} - {int(m['sog_a'])}", # NOVÉ: Střely na bránu
                        "Total Shots": f"{int(m['total_shots_h'])} - {int(m['total_shots_a'])}", # NOVÉ: Všechny střely
                        "xG": f"{m['xg_h']} - {m['xg_a']}",
                        "PI": f"{m['pi_h']} - {m['pi_a']}",
                        "Signal": signal,
                        "_stats": m # hidden data pro detail
                    })
                    prog.progress((i+1)/len(fixtures))
                
                prog.empty()
                st.session_state['data'] = pd.DataFrame(data_rows)

    # --- ZOBRAZENÍ TABULKY ---
    if 'data' in st.session_state and not st.session_state['data'].empty:
        df = st.session_state['data']
        
        # Stylování tabulky
        def color_signals(val):
            if '🔥' in val: return 'background-color: #d4edda; color: #155724; font-weight: bold'
            if '⚠️' in val: return 'background-color: #fff3cd; color: #856404; font-weight: bold'
            if '💤' in val: return 'background-color: #f8d7da; color: #721c24'
            return ''

        st.subheader("Přehled zápasů")
        
        # Vykreslení hlavní tabulky s novými sloupci
        st.dataframe(
            df[[
                "Time", "Home", "Tabulka", "Score", "Away", 
                "SoG", "Total Shots", "xG", "PI", "Signal"
            ]].style.map(color_signals, subset=['Signal']),
            use_container_width=True,
            column_config={
                "Tabulka": st.column_config.TextColumn("Postavení v lize (H vs A)"),
                "SoG": st.column_config.TextColumn("Střely na bránu"),
                "Total Shots": st.column_config.TextColumn("Střely Celkem")
            }
        )

else:
    st.info("👈 Pro spuštění zadej API Key.")
