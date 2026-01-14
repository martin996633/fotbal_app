import streamlit as st
import requests
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- KONFIGURACE ---
st.set_page_config(page_title="Real-Data ML Engine (Updated)", page_icon="📈", layout="wide")

# Mapování lig (API ID -> CSV Code)
LEAGUE_MAP = {
    39: "E0",   # Premier League
    140: "SP1", # La Liga
    78: "D1",   # Bundesliga
    135: "I1",  # Serie A
    61: "F1"    # Ligue 1
}
TARGET_LEAGUES = list(LEAGUE_MAP.keys())

# --- 1. ML ENGINE (HISTORIE + LETOŠNÍ SEZÓNA) ---
class RealHistoryML:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.accuracy = 0.0
        self.data_count = 0
        
    def load_and_train(self):
        """
        Stáhne data za MINULOU (23/24) i LETOŠNÍ (24/25) sezónu.
        """
        data_frames = []
        
        # Seznam sezón: 2324 = Minulá, 2425 = Letošní (aktuální)
        seasons = ["2324", "2425"]
        leagues = ["E0", "SP1", "D1", "I1", "F1"]
        
        base_url_template = "https://www.football-data.co.uk/mmz4281/{}/{}.csv"
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_steps = len(seasons) * len(leagues)
        step = 0

        for season in seasons:
            for l in leagues:
                step += 1
                status_text.text(f"Stahuji data: Sezóna {season}, Liga {l}...")
                progress_bar.progress(step / total_steps)
                
                try:
                    url = base_url_template.format(season, l)
                    # Načtení CSV přímo z URL
                    df = pd.read_csv(url)
                    
                    # Kontrola, zda CSV obsahuje potřebné sloupce (HST, AST = Střely na bránu, HC, AC = Rohy)
                    # FTR = Full Time Result (H/D/A)
                    required_cols = {'HST', 'AST', 'HC', 'AC', 'FTR'}
                    
                    if required_cols.issubset(df.columns):
                        subset = df[['HST', 'AST', 'HC', 'AC', 'FTR']].dropna()
                        data_frames.append(subset)
                except Exception:
                    # Pokud soubor neexistuje (např. začátek sezóny), prostě ho přeskočíme
                    continue

        progress_bar.empty()
        status_text.empty()

        if not data_frames:
            return 0.0

        # Spojení všech sezón a lig do jednoho velkého datasetu
        full_df = pd.concat(data_frames)
        self.data_count = len(full_df)
        
        # Feature Engineering (Rozdílové statistiky)
        # Model se učí: "O kolik byl domácí lepší ve střelách a rozích?"
        X = pd.DataFrame()
        X['sog_diff'] = full_df['HST'] - full_df['AST']
        X['corn_diff'] = full_df['HC'] - full_df['AC']
        
        # Target (Výsledek): 2=Home, 1=Draw, 0=Away
        y = full_df['FTR'].map({'H': 2, 'D': 1, 'A': 0})
        
        # Trénink modelu
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Random Forest s více stromy pro lepší stabilitu
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
        clf.fit(X_train_scaled, y_train)
        
        self.model = clf
        acc = clf.score(self.scaler.transform(X_test), y_test)
        self.accuracy = acc
        return acc

    def predict(self, sog_h, sog_a, corn_h, corn_a):
        """Aplikace modelu na LIVE data."""
        if not self.model: return [0.33, 0.33, 0.33]
        
        # Připravíme data ve stejném formátu jako při tréninku
        input_data = pd.DataFrame({
            'sog_diff': [sog_h - sog_a],
            'corn_diff': [corn_h - corn_a]
        })
        
        input_scaled = self.scaler.transform(input_data)
        return self.model.predict_proba(input_scaled)[0] # [Prob Away, Prob Draw, Prob Home]

# Cache modelu (aby se nestahoval při každém kliknutí, ale jen při startu)
@st.cache_resource
def get_ml_engine():
    ml = RealHistoryML()
    acc = ml.load_and_train()
    return ml, acc

# Inicializace ML Engine
try:
    ml_system, model_accuracy = get_ml_engine()
except Exception as e:
    st.error(f"Kritická chyba ML Engine: {e}")
    ml_system = None

# --- 2. LIVE DATA ENGINE (API) ---
class LiveDataEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        self.headers = {"x-apisports-key": self.api_key}
        self.base_url = "https://v3.football.api-sports.io"

    def get_live_fixtures(self):
        try:
            r = requests.get(f"{self.base_url}/fixtures", headers=self.headers, params={"live": "all"}).json()
            return [x for x in r.get('response', []) if x['league']['id'] in TARGET_LEAGUES]
        except: return []

    def get_stats(self, fid):
        try: return requests.get(f"{self.base_url}/fixtures/statistics", headers=self.headers, params={"fixture": fid}).json().get('response', [])
        except: return []

    @staticmethod
    def safe_get(stats, name):
        if not stats: return 0
        v = next((i['value'] for i in stats if i['type'] == name), 0)
        return float(v) if v else 0

# --- 3. UI APLIKACE ---
st.sidebar.title("⚙️ Nastavení")
api_key = st.secrets.get("FOOTBALL_API_KEY") or st.sidebar.text_input("API Key", type="password")

st.title("⚽ Live ML Predictor (Včetně sezóny 24/25)")

if ml_system and ml_system.data_count > 0:
    st.markdown(f"""
    <div style='background-color: #d4edda; padding: 10px; border-radius: 5px; color: #155724;'>
        ✅ <b>Model natrénován</b> na {ml_system.data_count} zápasech.<br>
        Zahrnuje data ze sezóny <b>2023/2024</b> i aktuální <b>2024/2025</b>.<br>
        Přesnost na testovacích datech: <b>{model_accuracy:.1%}</b>
    </div>
    """, unsafe_allow_html=True)
else:
    st.warning("Model se nepodařilo natrénovat. Zkontrolujte připojení k internetu.")

st.divider()

if api_key:
    engine = LiveDataEngine(api_key)
    
    if st.button("🚀 SPUSTIT PREDIKCI NA LIVE ZÁPASECH", type="primary"):
        with st.spinner("Stahuji aktuální statistiky ze stadionů..."):
            fixtures = engine.get_live_fixtures()
            
            if not fixtures:
                st.info("Právě se nehrají žádné zápasy v podporovaných ligách (Top 5).")
            else:
                for f in fixtures:
                    fid = f['fixture']['id']
                    
                    # Získání dat
                    stats_raw = engine.get_stats(fid)
                    
                    h_team = f['teams']['home']['name']
                    a_team = f['teams']['away']['name']
                    score = f"{f['goals']['home']}-{f['goals']['away']}"
                    elapsed = f['fixture']['status']['elapsed']
                    
                    # Parsing statistik
                    s_h, s_a = [], []
                    if stats_raw and len(stats_raw)==2:
                        if stats_raw[0]['team']['id'] == f['teams']['home']['id']:
                            s_h, s_a = stats_raw[0]['statistics'], stats_raw[1]['statistics']
                        else:
                            s_h, s_a = stats_raw[1]['statistics'], stats_raw[0]['statistics']
                    
                    # Features pro ML
                    sog_h = engine.safe_get(s_h, "Shots on Goal")
                    sog_a = engine.safe_get(s_a, "Shots on Goal")
                    corn_h = engine.safe_get(s_h, "Corner Kicks")
                    corn_a = engine.safe_get(s_a, "Corner Kicks")
                    
                    # ML Inference
                    probs = ml_system.predict(sog_h, sog_a, corn_h, corn_a)
                    # probs = [Away Win %, Draw %, Home Win %]
                    
                    # Vizualizace Karty Zápasu
                    with st.container():
                        c1, c2, c3 = st.columns([2, 3, 2])
                        
                        with c1:
                            st.subheader(f"{h_team}")
                            st.caption("vs")
                            st.subheader(f"{a_team}")
                            st.write(f"⏱ {elapsed}' | {f['league']['name']}")
                            
                        with c2:
                            st.markdown(f"<h1 style='text-align: center;'>{score}</h1>", unsafe_allow_html=True)
                            
                            st.write("**Pravděpodobnost výhry (ML Model)**")
                            
                            # Progress bar vizualizace
                            p_home = int(probs[2]*100)
                            p_draw = int(probs[1]*100)
                            p_away = int(probs[0]*100)
                            
                            st.progress(p_home, text=f"Domácí: {p_home}%")
                            st.progress(p_draw, text=f"Remíza: {p_draw}%")
                            st.progress(p_away, text=f"Hosté: {p_away}%")
                            
                        with c3:
                            st.markdown("### Vstupní data")
                            st.write(f"🎯 **Střely na bránu:** {int(sog_h)} - {int(sog_a)}")
                            st.write(f"🚩 **Rohy:** {int(corn_h)} - {int(corn_a)}")
                            
                            st.markdown("### AI Verdikt")
                            max_prob = max(probs)
                            if max_prob > 0.70:
                                if probs[2] == max_prob: st.success(f"🔥 Silná víra: DOMÁCÍ ({p_home}%)")
                                elif probs[0] == max_prob: st.success(f"🔥 Silná víra: HOSTÉ ({p_away}%)")
                            elif elapsed > 65 and (sog_h + sog_a < 3):
                                st.info("💤 Mrtvý zápas (Under)")
                            else:
                                st.warning("⚖️ Vyrovnané / Nejisté")

                        st.divider()

else:
    st.info("Zadej API Key pro spuštění.")
