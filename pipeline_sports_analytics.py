import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("Iniciando Pipeline de Dados Avançado (2002-2026)...")

# 1. CARREGAMENTO DOS DADOS
matches_hist = pd.read_csv('c:/Users/joao.marques/Downloads/archive/matches_1930_2022.csv')
ranking_hist = pd.read_csv('c:/Users/joao.marques/Downloads/archive/fifa_ranking_2022-10-06.csv')

schedule_2026 = pd.read_csv('c:/Users/joao.marques/Downloads/archive/schedule_2026.csv')
ranking_2026 = pd.read_csv('c:/Users/joao.marques/Downloads/archive/fifa_ranking_2026-06-08.csv')

# 2. PRÉ-PROCESSAMENTO: DERRETIMENTO DA BASE
matches_hist = matches_hist[matches_hist['Year'] >= 2002].copy()
cols_hist = ['Year', 'Host', 'home_team', 'away_team', 'home_score', 'away_score', 'Round', 'Date']
matches_hist = matches_hist[cols_hist].dropna(subset=['home_score', 'away_score'])

def melt_matches(df):
    home = df.copy()
    home['team'] = home['home_team']
    home['opponent'] = home['away_team']
    home['goals_scored'] = home.get('home_score', np.nan)
    home['is_host'] = (home['home_team'] == home['Host']).astype(int)
    home['is_home'] = 1
    
    away = df.copy()
    away['team'] = away['away_team']
    away['opponent'] = away['home_team']
    away['goals_scored'] = away.get('away_score', np.nan)
    away['is_host'] = (away['away_team'] == away['Host']).astype(int)
    away['is_home'] = 0
    
    return pd.concat([home, away], ignore_index=True)

df_hist = melt_matches(matches_hist)

# 3. FEATURE ENGINEERING HISTÓRICO
df_hist['Date'] = pd.to_datetime(df_hist['Date'])
df_hist = df_hist.sort_values(['Date'])

# Calculando a forma recente (Média de gols nas últimas 3 partidas dentro da mesma edição de Copa)
df_hist['team_recent_goals'] = df_hist.groupby(['Year', 'team'])['goals_scored'].transform(lambda x: x.rolling(3, min_periods=1).mean().shift(1))
df_hist['team_recent_goals'] = df_hist['team_recent_goals'].fillna(0)

df_hist['is_group_stage'] = df_hist['Round'].astype(str).str.contains('Group', case=False).astype(int)
df_hist['is_knockout'] = 1 - df_hist['is_group_stage']

df_hist = df_hist.merge(ranking_hist[['team', 'rank', 'points', 'association']], on='team', how='left')
df_hist.rename(columns={'rank': 'team_rank', 'points': 'team_points', 'association': 'team_confed'}, inplace=True)

opp_ranking = ranking_hist[['team', 'rank', 'points', 'association']].add_prefix('opp_')
df_hist = df_hist.merge(opp_ranking, left_on='opponent', right_on='opp_team', how='left')
df_hist.rename(columns={'opp_rank': 'opponent_rank', 'opp_points': 'opponent_points', 'opp_association': 'opponent_confed'}, inplace=True)
df_hist.drop('opp_team', axis=1, inplace=True)

df_hist = df_hist.dropna(subset=['team_rank', 'opponent_rank'])

df_hist['rank_diff'] = df_hist['opponent_rank'] - df_hist['team_rank'] 
df_hist['points_diff'] = df_hist['team_points'] - df_hist['opponent_points']
df_hist['same_confed'] = (df_hist['team_confed'] == df_hist['opponent_confed']).astype(int)
df_hist['host_points_diff'] = df_hist['is_host'] * df_hist['points_diff']

features = [
    'team_rank', 'team_points', 'opponent_rank', 'opponent_points', 
    'rank_diff', 'points_diff', 'is_host', 'is_home', 
    'is_knockout', 'same_confed', 'host_points_diff', 'team_recent_goals'
]
df_hist = df_hist.dropna(subset=features)

# 4. DIVISÃO TREINO E TESTE (Copa de 2022 como Target)
train = df_hist[df_hist['Year'] < 2022]
test = df_hist[df_hist['Year'] == 2022]

target = 'goals_scored'

X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

# 5. MODELAGEM
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_mae = mean_absolute_error(y_test, lr_preds)

rf = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
rf_mae = mean_absolute_error(y_test, rf_preds)

print(f"--- RESULTADOS NO CONJUNTO DE TESTE (COPA DE 2022) ---")
print(f"Baseline (Regressão Linear) - RMSE: {lr_rmse:.3f} | MAE: {lr_mae:.3f} gols")
print(f"Avançado (Random Forest)    - RMSE: {rf_rmse:.3f} | MAE: {rf_mae:.3f} gols")

# 6. INFERÊNCIA: PREVISÕES PARA A COPA DE 2026
schedule_2026['Host'] = 'United States' 
df_2026 = melt_matches(schedule_2026)

df_2026['is_group_stage'] = df_2026['Round'].astype(str).str.contains('Group', case=False).astype(int)
df_2026['is_knockout'] = 1 - df_2026['is_group_stage']

df_2026 = df_2026.merge(ranking_2026[['team', 'rank', 'points', 'association']], on='team', how='left')
df_2026.rename(columns={'rank': 'team_rank', 'points': 'team_points', 'association': 'team_confed'}, inplace=True)

opp_ranking_2026 = ranking_2026[['team', 'rank', 'points', 'association']].add_prefix('opp_')
df_2026 = df_2026.merge(opp_ranking_2026, left_on='opponent', right_on='opp_team', how='left')
df_2026.rename(columns={'opp_rank': 'opponent_rank', 'opp_points': 'opponent_points', 'opp_association': 'opponent_confed'}, inplace=True)
df_2026.drop('opp_team', axis=1, inplace=True)

df_2026['team_rank'] = df_2026['team_rank'].fillna(df_2026['team_rank'].mean())
df_2026['team_points'] = df_2026['team_points'].fillna(df_2026['team_points'].mean())
df_2026['opponent_rank'] = df_2026['opponent_rank'].fillna(df_2026['opponent_rank'].mean())
df_2026['opponent_points'] = df_2026['opponent_points'].fillna(df_2026['opponent_points'].mean())

df_2026['rank_diff'] = df_2026['opponent_rank'] - df_2026['team_rank']
df_2026['points_diff'] = df_2026['team_points'] - df_2026['opponent_points']
df_2026['same_confed'] = (df_2026['team_confed'] == df_2026['opponent_confed']).astype(int)

hosts_2026 = ['United States', 'Mexico', 'Canada']
df_2026['is_host'] = df_2026['team'].isin(hosts_2026).astype(int)
df_2026['host_points_diff'] = df_2026['is_host'] * df_2026['points_diff']

# Previsão da Fase de Grupos
# Como não temos os resultados de 2026, todos começam a copa com 0 de "forma recente"
df_2026['team_recent_goals'] = 0

X_2026 = df_2026[features]

df_2026['expected_goals'] = rf.predict(X_2026)
preview_2026 = df_2026[['Date', 'team', 'opponent', 'expected_goals']].dropna().sort_values(by='Date')
preview_2026.to_csv('c:/Users/joao.marques/Downloads/archive/previsoes_2026_avancadas.csv', index=False)

print("\n--- EXPECTATIVA DE GOLS (FASE DE GRUPOS 2026) ---")
print("Previsões salvas em 'previsoes_2026_avancadas.csv'. Amostra abaixo:")
print(preview_2026.head(20).to_string(index=False))

importances = rf.feature_importances_
fi_df = pd.DataFrame({'Feature': features, 'Importance': importances})
fi_df = fi_df.sort_values(by='Importance', ascending=False)
print("\n--- IMPORTÂNCIA DAS VARIÁVEIS (COM H4: FORMA RECENTE) ---")
print(fi_df.to_string(index=False))
