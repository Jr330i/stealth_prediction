# Problem Statement: NBA Predictive Modeling System (Team + Player + Market Integration)

## 1. Objective

Build a production-grade machine learning system that **predicts NBA game outcomes**, including:

### Team-level predictions

- Final scores (per team)
- Totals (combined points)
- Spreads (point differential)
- Win probabilities

### Player-level predictions

- Points, assists, rebounds, 3PM
- Minutes projections
- Usage rate projections

### Market-level outputs

- Implied fair odds for every market
- Probability distributions (not just point estimates)
- Edge calculations vs sportsbook lines

The final system must output **probabilistic predictions**, not just averages, suitable for risk-managed staking.

---

## 2. High-Level Requirements

### A. Data pipeline

Engineer a fully automated data ingestion system that collects:

1. **Historical game data** — box scores, play-by-play, team & player advanced stats, possession data, lineups, on/off splits
2. **Real-time game data** — injuries, starting lineups, minutes projections, rotation indicators
3. **Market data** — odds (moneyline, spreads, totals, props), line movements, closing lines
4. **Derived data** — pace estimates, efficiency metrics, player usage & per-possession rates

**Suggested data sources:** Basketball-Reference, NBA.com/stats, SportRadar / API-Basketball, OddsPortal / Pinnacle closing lines, Rotowire (injuries/minutes).

### B. Modeling requirements

#### 1. Team-level model (multi-stage)

1. **Possession model** — predict possessions per game using pace, opponent tempo, rest days, travel distance, back-to-back flags
2. **Offensive & defensive efficiency** — predict team offensive/defensive rating using recent form (weighted), lineup-adjusted strength, opponent matchups, injuries, pace-adjusted stats
3. **Scoring model** — `points = predicted_possessions * predicted_points_per_possession`
4. **Probabilistic output** — convert score predictions into normal/Poisson (or hybrid) distributions, Skellam (or related) for spreads, probabilities for win/spread/total outcomes

#### 2. Player-level model (three submodels)

1. **Minutes** — injury status, coach rotation patterns, foul risk, blowout probability, matchup dependency
2. **Usage** — usage rate, shot attempts, touches, assist opportunities
3. **Efficiency** — defensive matchups, shot profile, shot quality, recent form

Combine conceptually as: **Points ≈ f(minutes, usage, efficiency)**. All outputs must be probabilistic (distributions or calibrated intervals).

#### 3. Market integration

1. Convert model outputs → probability distributions
2. Compare vs sportsbook lines
3. Compute fair odds, model edge, Kelly stake
4. Flag bets meeting user-configured edge thresholds

### C. Performance targets

| Area | Goal | Stretch |
|------|------|---------|
| Team-level MAE | 3–6 points per team | < 4 points per team |
| Player-level MAE | 1.8–3.5 | ~2.0 |
| Calibration | Log-loss vs baselines; variance matches history | — |

### D. System requirements

1. **Scheduling** — Airflow or cron: daily ingestion + retraining
2. **Services** — ingestion, training, prediction API, odds comparison
3. **Data stores** — Postgres (or equivalent) for history, feature store, prediction cache, odds history
4. **Deployment** — Docker; REST API + batch predictions
5. **Monitoring** — errors, MAE tracking, drift, dashboards

---

## 3. Deliverables

1. Data pipelines  
2. Feature engineering framework  
3. Team model v1  
4. Player model v1  
5. Probabilistic engine (distributions + fair odds)  
6. Market edge engine  
7. Documentation + architecture diagram  
8. Deployment package (Docker + API)

---

## 4. Success criteria

- Reliable daily ingestion of stats, lineups, injuries, odds  
- Prediction API returns calibrated distributions  
- MAE reduction meets targets  
- Model consistently evaluated vs market-implied expectation (e.g. closing line)  
- Edge engine surfaces opportunities per configured thresholds  

---

## 5. Relation to this repository

The current `nba/` package provides a **baseline** path (ingest → team/player features → train → predict → `reports/nba_predictions.json`) and the **web UI** at `/nba` mirrors the football dashboard patterns (filter, bankroll, devigged two-way market, fractional Kelly, min edge from `config/settings.yaml`). This problem statement defines the **target production system**; implementation proceeds in phases without changing the football (corners) pipeline unless explicitly scoped.
