import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import datetime
import requests
import os
from scipy.stats import poisson
import numpy as np
import matplotlib.pyplot as plt
import google.generativeai as genai

# --- PARTE 1: CONFIGURAZIONE ---
API_FOOTBALL_KEY = st.secrets["API_FOOTBALL_KEY"]
API_KEY_WEATHER = st.secrets["API_KEY_WEATHER"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

CAMPIONATI = {
    "Premier League (Inghilterra)": {"id_api": 39, "nome_file": "premium_premier_league.csv", "citta_riferimento": "London"},
    "Serie A (Italia)": {"id_api": 135, "nome_file": "premium_serie_a.csv", "citta_riferimento": "Rome"},
    "La Liga (Spagna)": {"id_api": 140, "nome_file": "premium_la_liga.csv", "citta_riferimento": "Madrid"},
    "Bundesliga (Germania)": {"id_api": 78, "nome_file": "premium_bundesliga.csv", "citta_riferimento": "Berlin"},
    "Ligue 1 (Francia)": {"id_api": 61, "nome_file": "premium_ligue_1.csv", "citta_riferimento": "Paris"},
}

# --- PARTE 2: FUNZIONI ---
# (Tutte le funzioni per API, addestramento, etc. rimangono invariate)
def get_dati_stagione_api(league_id, season):
    url = "https://v3.football.api-sports.io/fixtures"
    headers = {'x-rapidapi-key': API_FOOTBALL_KEY}
    params = {'league': league_id, 'season': season}
    try:
        response = requests.get(url, headers=headers, params=params, timeout=30)
        response.raise_for_status()
        return response.json().get('response', [])
    except requests.exceptions.RequestException as e: return []
@st.cache_data
def load_historical_data_from_api(league_id, nome_file):
    if os.path.exists(nome_file):
        st.sidebar.info(f"Dati storici caricati da '{nome_file}'.")
        return pd.read_csv(nome_file)
    anno_attuale = datetime.date.today().year
    stagioni_da_scaricare = [anno_attuale - 3, anno_attuale - 2, anno_attuale - 1]
    all_matches = []
    st.sidebar.warning(f"Download una tantum dei dati storici...")
    progress_bar = st.sidebar.progress(0)
    for i, season in enumerate(stagioni_da_scaricare):
        matches_data = get_dati_stagione_api(league_id, season)
        for match in matches_data:
            if match.get('fixture', {}).get('status', {}).get('short') == 'FT' and match.get('goals', {}).get('home') is not None:
                all_matches.append({'Data': match['fixture']['date'].split('T')[0], 'Casa': match['teams']['home']['name'], 'Ospite': match['teams']['away']['name'], 'GolCasa': match['goals']['home'], 'GolOspite': match['goals']['away'], 'Risultato': 'H' if match['goals']['home'] > match['goals']['away'] else ('A' if match['goals']['away'] > match['goals']['home'] else 'D')})
        progress_bar.progress((i + 1) / len(stagioni_da_scaricare))
    if not all_matches: return None
    df = pd.DataFrame(all_matches)
    df.to_csv(nome_file, index=False)
    st.sidebar.success(f"Dati storici salvati.")
    progress_bar.empty()
    return df
@st.cache_data(ttl=3600)
def get_standings_from_api(league_id, season):
    if API_FOOTBALL_KEY.startswith("LA_TUA"): return None, None
    url = f"https://v3.football.api-sports.io/standings"
    headers = {'x-rapidapi-key': API_FOOTBALL_KEY}
    params = {'league': league_id, 'season': season}
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json().get('response', [])
        if not data or not data[0].get('league', {}).get('standings'): return None, None
        standings_data = data[0]['league']['standings'][0]
        clean_standings = [{'Pos': team_info['rank'], 'Squadra': team_info['team']['name'], 'Pts': team_info['points'], 'P': team_info['all']['played'], 'V': team_info['all']['win'], 'N': team_info['all']['draw'], 'S': team_info['all']['lose'], 'DR': team_info['goalsDiff']} for team_info in standings_data]
        df_standings = pd.DataFrame(clean_standings)
        teams = sorted(df_standings['Squadra'].unique())
        return df_standings, teams
    except: return None, None
@st.cache_data
def train_all_models(df_completo, num_partite_forma):
    df = df_completo.copy()
    df['Data'] = pd.to_datetime(df['Data'])
    df = df.sort_values('Data').reset_index(drop=True)
    all_features = []
    for index, row in df.iterrows():
        home_team, away_team, game_date = row['Casa'], row['Ospite'], row['Data']
        home_history = df[((df['Casa'] == home_team) | (df['Ospite'] == home_team)) & (df['Data'] < game_date)]
        away_history = df[((df['Casa'] == away_team) | (df['Ospite'] == away_team)) & (df['Data'] < game_date)]
        features = {}
        features['h_avg_scored_home'] = home_history[home_history['Casa'] == home_team]['GolCasa'].mean()
        features['h_avg_conceded_home'] = home_history[home_history['Casa'] == home_team]['GolOspite'].mean()
        features['a_avg_scored_away'] = away_history[away_history['Ospite'] == away_team]['GolOspite'].mean()
        features['a_avg_conceded_away'] = away_history[away_history['Ospite'] == away_team]['GolCasa'].mean()
        home_last_n, away_last_n = home_history.tail(num_partite_forma), away_history.tail(num_partite_forma)
        if not home_last_n.empty:
            features['h_form_scored_w'] = np.average(home_last_n.apply(lambda r: r['GolCasa'] if r['Casa'] == home_team else r['GolOspite'], axis=1), weights=np.arange(1, len(home_last_n) + 1))
        if not away_last_n.empty:
            features['a_form_scored_w'] = np.average(away_last_n.apply(lambda r: r['GolCasa'] if r['Casa'] == away_team else r['GolOspite'], axis=1), weights=np.arange(1, len(away_last_n) + 1))
        h2h_history = df[((df['Casa'] == home_team) & (df['Ospite'] == away_team)) | ((df['Casa'] == away_team) & (df['Ospite'] == home_team)) & (df['Data'] < game_date)].tail(3)
        if not h2h_history.empty:
            h2h_points = sum(3 if (r['Risultato'] == 'H' and r['Casa'] == home_team) or (r['Risultato'] == 'A' and r['Ospite'] == home_team) else 1 if r['Risultato'] == 'D' else 0 for _, r in h2h_history.iterrows())
            features['h2h_points_avg'] = h2h_points / len(h2h_history)
        else: features['h2h_points_avg'] = 1.5
        all_features.append(features)
    df_features = pd.DataFrame(all_features)
    df = pd.concat([df, df_features], axis=1).dropna().reset_index(drop=True)
    if df.empty: return None
    X = df.drop(columns=['Data', 'Casa', 'Ospite', 'GolCasa', 'GolOspite', 'Risultato'])
    df['TotaleGol'] = df['GolCasa'] + df['GolOspite']
    y_1x2, y_ou25, y_ou15, y_ggng = df['Risultato'], (df['TotaleGol'] > 2.5).astype(int), (df['TotaleGol'] > 1.5).astype(int), ((df['GolCasa'] > 0) & (df['GolOspite'] > 0)).astype(int)
    models = {
        '1x2': RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42).fit(X, y_1x2),
        'over_under_2_5': RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42).fit(X, y_ou25),
        'over_under_1_5': RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42).fit(X, y_ou15),
        'gg_ng': RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42).fit(X, y_ggng)
    }
    return models, df
def get_latest_features(team, date, df_full, is_home, num_partite_forma):
    history = df_full[((df_full['Casa'] == team) | (df_full['Ospite'] == team)) & (df_full['Data'] < date)]
    if history.empty:
        st.warning(f"Dati storici per **{team}** non trovati. Vengono usate le medie del campionato.")
        features = {}
        prefix = 'h' if is_home else 'a'
        if is_home:
            features[f'{prefix}_avg_scored_home'] = df_full['GolCasa'].mean()
            features[f'{prefix}_avg_conceded_home'] = df_full['GolOspite'].mean()
        else:
            features[f'{prefix}_avg_scored_away'] = df_full['GolOspite'].mean()
            features[f'{prefix}_avg_conceded_away'] = df_full['GolCasa'].mean()
        features[f'{prefix}_form_scored_w'] = (df_full['GolCasa'].mean() + df_full['GolOspite'].mean()) / 2
        return features
    features = {}
    prefix = 'h' if is_home else 'a'
    if is_home:
        features[f'{prefix}_avg_scored_home'] = history[history['Casa'] == team]['GolCasa'].mean()
        features[f'{prefix}_avg_conceded_home'] = history[history['Casa'] == team]['GolOspite'].mean()
    else:
        features[f'{prefix}_avg_scored_away'] = history[history['Ospite'] == team]['GolOspite'].mean()
        features[f'{prefix}_avg_conceded_away'] = history[history['Ospite'] == team]['GolCasa'].mean()
    last_n = history.tail(num_partite_forma)
    if not last_n.empty:
        features[f'{prefix}_form_scored_w'] = np.average(last_n.apply(lambda r: r['GolCasa'] if r['Casa'] == team else r['GolOspite'], axis=1), weights=np.arange(1, len(last_n) + 1))
    else: features[f'{prefix}_form_scored_w'] = (history.apply(lambda r: r['GolCasa'] if r['Casa'] == team else r['GolOspite'], axis=1).mean())
    return features
def predict_risultato_esatto(df_storico, squadra_casa, squadra_ospite):
    media_gol_casa_campionato = df_storico['GolCasa'].mean()
    media_gol_ospite_campionato = df_storico['GolOspite'].mean()
    attacco_casa = df_storico[df_storico['Casa'] == squadra_casa]['GolCasa'].mean() / media_gol_casa_campionato
    difesa_casa = df_storico[df_storico['Casa'] == squadra_casa]['GolOspite'].mean() / media_gol_ospite_campionato
    attacco_ospite = df_storico[df_storico['Ospite'] == squadra_ospite]['GolOspite'].mean() / media_gol_ospite_campionato
    difesa_ospite = df_storico[df_storico['Ospite'] == squadra_ospite]['GolCasa'].mean() / media_gol_casa_campionato
    if pd.isna(attacco_casa): attacco_casa = 1.0
    if pd.isna(difesa_casa): difesa_casa = 1.0
    if pd.isna(attacco_ospite): attacco_ospite = 1.0
    if pd.isna(difesa_ospite): difesa_ospite = 1.0
    gol_attesi_casa = attacco_casa * difesa_ospite * media_gol_casa_campionato
    gol_attesi_ospite = attacco_ospite * difesa_casa * media_gol_ospite_campionato
    risultati = {}
    for i in range(7):
        for j in range(7):
            prob = poisson.pmf(i, gol_attesi_casa) * poisson.pmf(j, gol_attesi_ospite)
            risultati[f'{i}-{j}'] = prob
    return sorted(risultati.items(), key=lambda x: x[1], reverse=True)[:5]
@st.cache_data(ttl=3600)
def get_weather(city_name, api_key):
    if api_key.startswith("LA_TUA"): return "Non disponibile"
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={api_key}&units=metric&lang=it"
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        if response.status_code == 200: return f"{data['weather'][0]['description'].capitalize()}, {data['main']['temp']:.0f}°C"
    except: return "Non disponibile"
def analizza_partita_con_gemini(prompt):
    if GEMINI_API_KEY.startswith("LA_TUA"): return "Errore: Chiave API di Gemini non inserita.", ""
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(prompt)
        parts = response.text.split("---CHART_CODE---")
        analysis_text = parts[0].strip()
        chart_code = parts[1].strip() if len(parts) > 1 else ""
        if chart_code.startswith("```python"): chart_code = chart_code[9:]
        if chart_code.endswith("```"): chart_code = chart_code[:-3]
        return analysis_text, chart_code.strip()
    except Exception as e: return f"Errore durante la chiamata a Gemini: {e}", ""


# --- INTERFACCIA STREAMLIT ---
st.set_page_config(page_title="Analizzatore AI Premium", page_icon="🚀", layout="wide")
st.sidebar.title("Impostazioni")
campionato_selezionato = st.sidebar.selectbox("Scegli un campionato:", options=list(CAMPIONATI.keys()))
num_partite_forma = st.sidebar.slider("N. partite per stato di forma:", min_value=3, max_value=20, value=8)

st.title(f'🚀 Analizzatore Premium per {campionato_selezionato}')

# Controllo chiavi API
if any(key.startswith("LA_TUA") for key in [API_FOOTBALL_KEY, GEMINI_API_KEY, API_KEY_WEATHER]):
    st.error("Per favore, inserisci tutte e tre le chiavi API nel codice per un'esperienza completa.")
    st.stop()

info_campionato = CAMPIONATI[campionato_selezionato]
id_api, nome_file_storico, citta_riferimento = info_campionato['id_api'], info_campionato['nome_file'], info_campionato['citta_riferimento']

# Caricamento dati
anno_attuale = datetime.date.today().year
df_standings, teams = get_standings_from_api(id_api, anno_attuale)
if df_standings is None:
    st.warning(f"Classifica per la stagione {anno_attuale} non trovata. Tento con la stagione precedente...")
    df_standings, teams = get_standings_from_api(id_api, anno_attuale - 1)
if df_standings is None:
    st.error("Errore critico nel recupero della classifica.")
    st.stop()
st.success("Classifica e lista squadre caricate con successo da API-Football.")
df_completo = load_historical_data_from_api(id_api, nome_file_storico)
if df_completo is None: st.stop()

# Visualizzazione Sidebar
st.sidebar.markdown("---")
st.sidebar.header("Classifica Attuale")
st.sidebar.dataframe(df_standings.set_index('Pos'))

# Selezione partita
st.header("Seleziona la Partita")
col1, col2 = st.columns(2)
with col1: squadra_casa = st.selectbox('Squadra di casa:', teams, key='home_team')
with col2: squadra_ospite = st.selectbox('Squadra ospite:', [t for t in teams if t != squadra_casa], key='away_team')

st.markdown("---")

# --- NUOVO LAYOUT E LOGICA CORRETTA ---

# Pulsante unico per avviare tutta l'analisi
if st.button("🔮 Genera Analisi Completa"):
    
    # SEZIONE 1: ANALISI STATISTICA
    st.subheader("📈 La Nostra Analisi Statistica")
    with st.spinner('Addestramento modelli statistici...'):
        models, df_trained = train_all_models(df_completo, num_partite_forma)
    
    if models is None:
        st.error("Errore durante l'addestramento dei modelli.")
    else:
        df_completo['Data'] = pd.to_datetime(df_completo['Data'])
        today = pd.to_datetime(datetime.date.today())
        home_features = get_latest_features(squadra_casa, today, df_trained, True, num_partite_forma)
        away_features = get_latest_features(squadra_ospite, today, df_trained, False, num_partite_forma)
        h2h_history = df_completo[((df_completo['Casa'] == squadra_casa) & (df_completo['Ospite'] == squadra_ospite)) | ((df_completo['Casa'] == squadra_ospite) & (df_completo['Ospite'] == squadra_casa))].tail(3)
        if not h2h_history.empty:
            h2h_points = sum(3 if (r['Risultato'] == 'H' and r['Casa'] == squadra_casa) or (r['Risultato'] == 'A' and r['Ospite'] == squadra_casa) else 1 if r['Risultato'] == 'D' else 0 for _, r in h2h_history.iterrows())
            h2h_points_avg = h2h_points / len(h2h_history)
        else: h2h_points_avg = 1.5
        features_dict = {**home_features, **away_features, 'h2h_points_avg': h2h_points_avg}
        for k, v in features_dict.items():
            if pd.isna(v): features_dict[k] = df_trained.drop(columns=['Data', 'Casa', 'Ospite', 'Risultato', 'TotaleGol']).mean()[k]
        features_df = pd.DataFrame([features_dict])[models['1x2'].feature_names_in_]
        
        # Calcolo di tutti i pronostici
        pred_1x2, prob_1x2 = models['1x2'].predict(features_df)[0], models['1x2'].predict_proba(features_df)
        pred_ou25, prob_ou25 = models['over_under_2_5'].predict(features_df)[0], models['over_under_2_5'].predict_proba(features_df)
        pred_ou15, prob_ou15 = models['over_under_1_5'].predict(features_df)[0], models['over_under_1_5'].predict_proba(features_df)
        pred_ggng, prob_ggng = models['gg_ng'].predict(features_df)[0], models['gg_ng'].predict_proba(features_df)
        risultati_esatti = predict_risultato_esatto(df_completo, squadra_casa, squadra_ospite)

        # Visualizzazione dei risultati statistici
        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            st.markdown("##### 🎲 Esito Finale (1X2)")
            risultati_map = {'H': '1', 'D': 'X', 'A': '2'}
            st.success(f"**Pronostico: {risultati_map[pred_1x2]}**")
            st.write(f"Prob. 1: `{prob_1x2[0][models['1x2'].classes_.tolist().index('H')]*100:.1f}%`")
            st.write(f"Prob. X: `{prob_1x2[0][models['1x2'].classes_.tolist().index('D')]*100:.1f}%`")
            st.write(f"Prob. 2: `{prob_1x2[0][models['1x2'].classes_.tolist().index('A')]*100:.1f}%`")
        with res_col2:
            st.markdown("##### 📈 Over / Under")
            st.success(f"O/U 1.5: **{'Over' if pred_ou15 == 1 else 'Under'}**")
            st.write(f"Prob. Over: `{prob_ou15[0][1]*100:.1f}%`")
            st.success(f"O/U 2.5: **{'Over' if pred_ou25 == 1 else 'Under'}**")
            st.write(f"Prob. Over: `{prob_ou25[0][1]*100:.1f}%`")
        with res_col3:
            st.markdown("##### ⚽ Goal / No Goal")
            st.success(f"**Pronostico: {'Goal' if pred_ggng == 1 else 'No Goal'}**")
            st.write(f"Prob. Goal: `{prob_ggng[0][1]*100:.1f}%`")
            st.write(f"Prob. No Goal: `{prob_ggng[0][0]*100:.1f}%`")
        
        st.markdown("##### 🔢 Risultato Esatto (Top 5)")
        st.dataframe(pd.DataFrame(risultati_esatti, columns=['Risultato', 'Probabilità (%)']).assign(Probabilità=lambda df: df['Probabilità (%)'] * 100).set_index('Risultato'))

    st.divider()

    # SEZIONE 2: ANALISI AI
    st.subheader("🤖 Il Parere dell'AI (Gemini)")
    with st.spinner("L'analista AI sta studiando la partita..."):
        meteo = get_weather(citta_riferimento, API_KEY_WEATHER)
        info_casa = df_standings[df_standings['Squadra'] == squadra_casa].iloc[0]
        info_ospite = df_standings[df_standings['Squadra'] == squadra_ospite].iloc[0]
        ultime_5_casa = df_completo[((df_completo['Casa'] == squadra_casa) | (df_completo['Ospite'] == squadra_casa))].tail(5)
        ultime_5_ospite = df_completo[((df_completo['Casa'] == squadra_ospite) | (df_completo['Ospite'] == squadra_ospite))].tail(5)
        scontri_diretti = df_completo[((df_completo['Casa'] == squadra_casa) & (df_completo['Ospite'] == squadra_ospite)) | ((df_completo['Casa'] == squadra_ospite) & (df_completo['Ospite'] == squadra_casa))].tail(3)
        squadra_casa_cleaned, squadra_ospite_cleaned = squadra_casa.replace("'", "\\'"), squadra_ospite.replace("'", "\\'")

        prompt = f"""
        Sei un modello AI quantitativo specializzato in analisi calcistica. Il tuo unico obiettivo è interpretare i dati forniti per estrarre insight statistici chiave.

        **CONTESTO PARTITA:**
        - Partita: {squadra_casa} vs {squadra_ospite}
        - Campionato: {campionato_selezionato}
        - Meteo: {meteo}
        - Classifica: {squadra_casa} ({info_casa['Pos']}°, {info_casa['Pts']} pts) vs {squadra_ospite} ({info_ospite['Pos']}°, {info_ospite['Pts']} pts).
        - Scontri Diretti (ultimi 3):\n{scontri_diretti[['Casa', 'Ospite', 'GolCasa', 'GolOspite']].to_string(index=False)}
        - Ultime 5 partite {squadra_casa}:\n{ultime_5_casa[['Casa', 'Ospite', 'GolCasa', 'GolOspite']].to_string(index=False)}

        **IL TUO COMPITO:**
        1. **Fattori Chiave:** Fornisci una lista puntata di 3-4 osservazioni quantitative che ritieni più influenti per il pronostico.
        2. **Pronostico AI:** Fornisci stime percentuali per 1, X, 2 e i 3 risultati esatti più probabili. Nessun altro testo.
        3. **Codice Grafico:** Genera codice Python Matplotlib per un grafico a torta che visualizzi le probabilità 1, X, 2 da te calcolate.
        
        Separa la tua risposta dal codice del grafico usando la riga '---CHART_CODE---'.
        """
        
        analysis_text, chart_code = analizza_partita_con_gemini(prompt)

        st.markdown("##### ✍️ Analisi Quantitativa di Gemini")
        st.markdown(analysis_text)
        
        if chart_code:
            st.markdown("##### 📊 Visualizzazione AI")
            try:
                fig, ax = plt.subplots()
                exec(chart_code, {'plt': plt, 'ax': ax, 'squadra_casa': squadra_casa_cleaned, 'squadra_ospite': squadra_ospite_cleaned})
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Errore durante la generazione del grafico AI: {e}")
                st.code(chart_code)