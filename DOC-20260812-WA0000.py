import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Tactical Football Analyzer",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


MODEL_WEIGHTS = {
    "first_half": 0.25,
    "attack": 0.20,
    "defense": 0.20,
    "recent_form": 0.15,
    "home_away": 0.10,
    "context_squad": 0.10,
}

BASELINES = {
    "ht_goal_share": 0.44,
    "team_ht_lambda": 0.58,
    "min_lambda": 0.05,
    "max_lambda": 2.50,
    "matrix_max_goals": 5,
}

STATUS_WAITING = "STATUS: WAITING FOR DATA"
STATUS_PROGRESS = "STATUS: ANALYSIS IN PROGRESS"
STATUS_COMPLETE = "STATUS: ANALYSIS COMPLETE"


# ============================================================
# STYLING
# ============================================================
CUSTOM_CSS = """
<style>
    :root {
        --bg-main: #07111f;
        --bg-card: #0d1b2a;
        --bg-soft: #13273d;
        --bg-panel: rgba(13, 27, 42, 0.92);
        --line: rgba(122, 162, 214, 0.20);
        --line-strong: rgba(70, 202, 255, 0.35);
        --text-main: #f5f7fb;
        --text-soft: #9fb3c8;
        --cyan: #53d8fb;
        --emerald: #1fd29a;
        --orange: #ff9f43;
        --red: #ff5d73;
        --blue: #4f8cff;
        --shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
    }

    .stApp {
        background:
            radial-gradient(circle at top right, rgba(83, 216, 251, 0.08), transparent 22%),
            linear-gradient(135deg, #050b16 0%, #07111f 40%, #0a1726 100%);
        color: var(--text-main);
    }

    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #06101b 0%, #0c1623 100%);
        border-right: 1px solid rgba(83, 216, 251, 0.12);
    }

    [data-testid="stSidebar"] * {
        color: var(--text-main);
    }

    .header-shell {
        background: linear-gradient(135deg, rgba(16, 32, 54, 0.96), rgba(8, 18, 31, 0.96));
        border: 1px solid var(--line-strong);
        border-radius: 22px;
        padding: 1.4rem 1.5rem 1.2rem 1.5rem;
        box-shadow: var(--shadow);
        margin-bottom: 1rem;
        position: relative;
        overflow: hidden;
    }

    .header-shell:before {
        content: "";
        position: absolute;
        inset: 0;
        background: linear-gradient(90deg, transparent, rgba(83, 216, 251, 0.08), transparent);
        transform: translateX(-100%);
        animation: sweep 4.6s linear infinite;
    }

    @keyframes sweep {
        100% { transform: translateX(100%); }
    }

    .hero-title {
        font-size: clamp(1.8rem, 2.8vw, 3.0rem);
        font-weight: 800;
        letter-spacing: 0.04em;
        margin: 0;
    }

    .hero-subtitle {
        color: var(--cyan);
        font-size: 0.95rem;
        letter-spacing: 0.20em;
        text-transform: uppercase;
        margin-top: 0.35rem;
    }

    .panel-card {
        background: var(--bg-panel);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1rem 1rem 0.85rem 1rem;
        box-shadow: var(--shadow);
        backdrop-filter: blur(6px);
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: var(--text-main);
        text-transform: uppercase;
        margin-bottom: 0.85rem;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
        gap: 0.85rem;
        margin-bottom: 0.8rem;
    }

    .kpi-card {
        background: linear-gradient(180deg, rgba(14, 28, 45, 0.95), rgba(10, 18, 30, 0.95));
        border: 1px solid rgba(83, 216, 251, 0.15);
        border-radius: 16px;
        padding: 0.9rem;
        min-height: 108px;
        box-shadow: var(--shadow);
    }

    .kpi-label {
        color: var(--text-soft);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }

    .kpi-value {
        font-size: 1.5rem;
        font-weight: 800;
        color: var(--text-main);
        line-height: 1.1;
    }

    .kpi-sub {
        color: var(--text-soft);
        font-size: 0.78rem;
        margin-top: 0.35rem;
    }

    .status-pill {
        display: inline-block;
        padding: 0.5rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.86rem;
        letter-spacing: 0.03em;
        border: 1px solid rgba(83, 216, 251, 0.22);
        background: rgba(14, 27, 43, 0.92);
        margin: 0.35rem 0 0.4rem 0;
    }

    .badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.22rem 0.55rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }

    .badge-cyan { background: rgba(83, 216, 251, 0.12); color: var(--cyan); border: 1px solid rgba(83, 216, 251, 0.20); }
    .badge-green { background: rgba(31, 210, 154, 0.12); color: var(--emerald); border: 1px solid rgba(31, 210, 154, 0.20); }
    .badge-orange { background: rgba(255, 159, 67, 0.12); color: var(--orange); border: 1px solid rgba(255, 159, 67, 0.20); }
    .badge-red { background: rgba(255, 93, 115, 0.12); color: var(--red); border: 1px solid rgba(255, 93, 115, 0.20); }

    .report-box {
        background: linear-gradient(180deg, rgba(10, 19, 30, 0.98), rgba(7, 14, 24, 0.98));
        border: 1px solid rgba(83, 216, 251, 0.18);
        border-radius: 18px;
        padding: 1.15rem;
        box-shadow: var(--shadow);
        white-space: pre-wrap;
        font-family: "SFMono-Regular", Consolas, monospace;
        font-size: 0.96rem;
        line-height: 1.65;
    }

    .scenario-card {
        background: linear-gradient(180deg, rgba(11, 25, 40, 0.96), rgba(8, 16, 27, 0.96));
        border: 1px solid rgba(83, 216, 251, 0.18);
        border-radius: 18px;
        padding: 1rem;
        box-shadow: var(--shadow);
        height: 100%;
    }

    .scenario-rank {
        color: var(--cyan);
        font-size: 0.78rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }

    .scenario-score {
        font-size: 2.2rem;
        font-weight: 900;
        margin-bottom: 0.35rem;
    }

    .scenario-prob {
        font-size: 1.0rem;
        font-weight: 700;
        color: var(--emerald);
        margin-bottom: 0.6rem;
    }

    .small-note {
        color: var(--text-soft);
        font-size: 0.84rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        overflow-x: auto;
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(14, 27, 43, 0.8);
        color: var(--text-main);
        border: 1px solid rgba(83, 216, 251, 0.12);
        border-radius: 12px;
        padding: 0.55rem 0.9rem;
    }

    .stTabs [aria-selected="true"] {
        background: rgba(30, 61, 95, 0.92) !important;
        color: white !important;
        border-color: rgba(83, 216, 251, 0.38) !important;
    }

    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(83, 216, 251, 0.24);
        background: linear-gradient(180deg, #17457d, #10355e);
        color: white;
        font-weight: 800;
        width: 100%;
        min-height: 3rem;
        box-shadow: var(--shadow);
    }

    .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: rgba(12, 22, 35, 0.94);
        border: 1px solid rgba(83, 216, 251, 0.12);
        padding: 0.7rem 0.9rem;
        border-radius: 15px;
    }

    div[data-testid="stMetric"] label {
        color: var(--text-soft) !important;
    }

    .sidebar-block {
        background: rgba(10, 18, 30, 0.9);
        border: 1px solid rgba(83, 216, 251, 0.12);
        border-radius: 16px;
        padding: 0.85rem;
        margin-bottom: 1rem;
    }

    .engine-online {
        color: var(--emerald);
        font-weight: 800;
    }

    @media (max-width: 768px) {
        .main .block-container { padding-top: 0.9rem; }
        .header-shell { padding: 1rem; }
        .panel-card { padding: 0.9rem; }
        .scenario-score { font-size: 1.8rem; }
    }
</style>
"""


# ============================================================
# DATA CLASSES
# ============================================================
@dataclass
class ComponentResult:
    value: Optional[float]
    completeness: float
    details: str


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def safe_float(value) -> Optional[float]:
    """Convert input to float when possible, otherwise return None."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def to_fraction(value: Optional[float]) -> Optional[float]:
    """Accept percentages as 0-100 or fractions as 0-1."""
    if value is None:
        return None
    if value > 1:
        return value / 100.0
    return value


def calculate_implied_probability(odds: Optional[float]) -> Optional[float]:
    """Return raw implied probability from decimal odds."""
    if odds is None or odds <= 1:
        return None
    return 1.0 / odds


def poisson_probability(lmbda: float, k: int) -> float:
    """Poisson probability P(X=k)."""
    if lmbda < 0 or k < 0:
        return 0.0
    return math.exp(-lmbda) * (lmbda ** k) / math.factorial(k)


def collect_numeric(values: List[Optional[float]]) -> List[float]:
    return [float(v) for v in values if v is not None]


def weighted_arithmetic_and_geometric_mean(values: Dict[str, float], weights: Dict[str, float]) -> float:
    """Blend weighted arithmetic and geometric means to avoid a trivial simple average."""
    if not values:
        return BASELINES["team_ht_lambda"]

    total_weight = sum(weights.values())
    if total_weight <= 0:
        return BASELINES["team_ht_lambda"]

    normalized = {k: v / total_weight for k, v in weights.items()}
    arithmetic = sum(normalized[k] * values[k] for k in values)
    geometric = math.exp(sum(normalized[k] * math.log(max(values[k], BASELINES["min_lambda"])) for k in values))
    return 0.60 * arithmetic + 0.40 * geometric


# ============================================================
# COMPONENT CALCULATIONS
# ============================================================
def calculate_team_strength(team: Dict, opponent: Dict, side: str) -> Dict[str, ComponentResult]:
    """Create per-component estimated first-half goal intensities for one team."""
    components: Dict[str, ComponentResult] = {}
    ht_share = BASELINES["ht_goal_share"]
    location_key = "home" if side == "home" else "away"
    opp_location_key = "away" if side == "home" else "home"

    # RECENT FORM
    form_values = collect_numeric([
        team["form"].get("avg_scored"),
        opponent["form"].get("avg_conceded"),
    ])
    goal_diff = team["form"].get("goal_diff")
    form_completeness = len(form_values) / 2 + (1 if goal_diff is not None else 0) / 3
    if form_values:
        base_form = np.mean(form_values) * ht_share
        gd_adjustment = 0.0 if goal_diff is None else clamp(goal_diff / 20.0, -0.12, 0.18)
        form_lambda = clamp(base_form * (1 + gd_adjustment), BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["recent_form"] = ComponentResult(
            value=form_lambda,
            completeness=form_completeness,
            details="Basé sur la production récente, les buts concédés adverses et la différence de buts.",
        )
    else:
        components["recent_form"] = ComponentResult(
            value=None,
            completeness=form_completeness,
            details="Données de forme récente insuffisantes.",
        )

    # ATTACK
    conversion = to_fraction(team["attack"].get("conversion"))
    attack_parts = collect_numeric([
        team["attack"].get("xg"),
        team["attack"].get("shots"),
        team["attack"].get("shots_on_target"),
        team["attack"].get("big_chances"),
        conversion,
    ])
    attack_completeness = len(attack_parts) / 5
    if attack_parts:
        xg = team["attack"].get("xg") or 0
        shots = team["attack"].get("shots") or 0
        sot = team["attack"].get("shots_on_target") or 0
        big_chances = team["attack"].get("big_chances") or 0
        conv = conversion or 0
        full_match_attack_est = (
            0.38 * xg
            + 0.030 * shots
            + 0.110 * sot
            + 0.150 * big_chances
            + 0.95 * conv
        )
        attack_lambda = clamp(full_match_attack_est * ht_share, BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["attack"] = ComponentResult(
            value=attack_lambda,
            completeness=attack_completeness,
            details="Basé sur xG, volume de tirs, tirs cadrés, grosses occasions et conversion.",
        )
    else:
        components["attack"] = ComponentResult(
            value=None,
            completeness=attack_completeness,
            details="Données offensives insuffisantes.",
        )

    # DEFENSE (opponent weakness)
    defense_parts = collect_numeric([
        opponent["defense"].get("xga"),
        opponent["defense"].get("goals_conceded"),
        opponent["defense"].get("shots_conceded"),
        opponent["defense"].get("shots_on_target_conceded"),
        opponent["defense"].get("clean_sheets"),
        opponent["defense"].get("errors_leading_goal"),
    ])
    defense_completeness = len(defense_parts) / 6
    if defense_parts:
        xga = opponent["defense"].get("xga") or 0
        gc = opponent["defense"].get("goals_conceded") or 0
        shots_c = opponent["defense"].get("shots_conceded") or 0
        sot_c = opponent["defense"].get("shots_on_target_conceded") or 0
        clean_sheets = opponent["defense"].get("clean_sheets") or 0
        errors = opponent["defense"].get("errors_leading_goal") or 0
        opponent_weakness = (
            0.34 * xga
            + 0.16 * gc
            + 0.018 * shots_c
            + 0.060 * sot_c
            + 0.110 * errors
            - 0.055 * clean_sheets
        )
        defense_lambda = clamp(opponent_weakness * ht_share, BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["defense"] = ComponentResult(
            value=defense_lambda,
            completeness=defense_completeness,
            details="Mesure la vulnérabilité défensive adverse pour la première période.",
        )
    else:
        components["defense"] = ComponentResult(
            value=None,
            completeness=defense_completeness,
            details="Données défensives insuffisantes.",
        )

    # FIRST HALF (priority component)
    fh_freqs = collect_numeric([
        to_fraction(team["first_half"].get("freq_0_0")),
        to_fraction(team["first_half"].get("freq_1_0")),
        to_fraction(team["first_half"].get("freq_0_1")),
        to_fraction(team["first_half"].get("freq_1_1")),
    ])
    fh_values = collect_numeric([
        team["first_half"].get("goals_scored_ht"),
        opponent["first_half"].get("goals_conceded_ht"),
        team["first_half"].get("avg_goals_ht"),
    ])
    fh_completeness = (len(fh_values) + len(fh_freqs)) / 7
    if fh_values:
        base_first_half = np.mean(fh_values)
        freq_00 = to_fraction(team["first_half"].get("freq_0_0")) or 0
        freq_10 = to_fraction(team["first_half"].get("freq_1_0")) or 0
        freq_01 = to_fraction(team["first_half"].get("freq_0_1")) or 0
        freq_11 = to_fraction(team["first_half"].get("freq_1_1")) or 0
        frequency_factor = 1 + 0.32 * (freq_10 + freq_11) - 0.22 * freq_00 - 0.05 * freq_01
        fh_lambda = clamp(base_first_half * frequency_factor, BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["first_half"] = ComponentResult(
            value=fh_lambda,
            completeness=fh_completeness,
            details="Composante prioritaire soutenue par les tendances de première période et les fréquences de scores HT.",
        )
    else:
        components["first_half"] = ComponentResult(
            value=None,
            completeness=fh_completeness,
            details="Données de première période insuffisantes.",
        )

    # HOME/AWAY
    team_location = team["home_away"].get(location_key, {})
    opp_location = opponent["home_away"].get(opp_location_key, {})
    home_away_values = collect_numeric([
        team_location.get("goals_scored"),
        opp_location.get("goals_conceded"),
    ])
    home_away_completeness = len(home_away_values) / 2
    if home_away_values:
        loc_win_rate = to_fraction(team_location.get("win_rate")) or 0.0
        loc_draw_rate = to_fraction(team_location.get("draw_rate")) or 0.0
        loc_factor = 1 + 0.18 * loc_win_rate + 0.05 * loc_draw_rate
        home_away_lambda = clamp(np.mean(home_away_values) * ht_share * loc_factor, BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["home_away"] = ComponentResult(
            value=home_away_lambda,
            completeness=home_away_completeness,
            details="Ajuste la projection via le profil domicile/extérieur et les taux de résultats sur le lieu du match.",
        )
    else:
        components["home_away"] = ComponentResult(
            value=None,
            completeness=home_away_completeness,
            details="Données domicile/extérieur insuffisantes.",
        )

    # CONTEXT + SQUAD
    context = team["context"]
    squad = team["squad"]
    context_values = collect_numeric([
        context.get("importance"),
        context.get("fatigue"),
        context.get("recent_schedule"),
        context.get("home_advantage"),
        squad.get("absences"),
        squad.get("suspensions"),
        squad.get("injuries"),
        squad.get("rotation_probable"),
        squad.get("key_players_unavailable"),
    ])
    context_completeness = len(context_values) / 9
    if context_values:
        importance = context.get("importance") or 5
        fatigue = context.get("fatigue") or 5
        schedule = context.get("recent_schedule") or 5
        home_advantage = context.get("home_advantage") or (7 if side == "home" else 4)
        absences = squad.get("absences") or 0
        suspensions = squad.get("suspensions") or 0
        injuries = squad.get("injuries") or 0
        rotation = squad.get("rotation_probable") or 5
        key_missing = squad.get("key_players_unavailable") or 0

        positive = 0.05 * (importance - 5) + 0.05 * (home_advantage - 5)
        negative = 0.045 * (fatigue - 5) + 0.045 * (schedule - 5) + 0.08 * absences + 0.09 * suspensions + 0.07 * injuries + 0.04 * rotation + 0.12 * key_missing
        adjustment = clamp(1 + positive - negative, 0.65, 1.22)
        context_lambda = clamp(BASELINES["team_ht_lambda"] * adjustment, BASELINES["min_lambda"], BASELINES["max_lambda"])
        components["context_squad"] = ComponentResult(
            value=context_lambda,
            completeness=context_completeness,
            details="Ajustement via enjeu, fatigue, calendrier, avantage du lieu et disponibilité de l'effectif.",
        )
    else:
        components["context_squad"] = ComponentResult(
            value=None,
            completeness=context_completeness,
            details="Données de contexte/effectif insuffisantes.",
        )

    return components


# ============================================================
# MODEL CORE
# ============================================================
def calculate_lambda(team: Dict, opponent: Dict, side: str, custom_weights: Dict[str, float] = MODEL_WEIGHTS) -> Dict:
    """Estimate team first-half lambda with adaptive weighting based on data availability."""
    component_results = calculate_team_strength(team, opponent, side)

    available_values = {}
    active_weights = {}
    completeness_scores = []

    for key, result in component_results.items():
        completeness_scores.append(result.completeness)
        if result.value is not None:
            availability_factor = max(0.35, result.completeness)
            active_weights[key] = custom_weights[key] * availability_factor
            available_values[key] = result.value

    if not available_values:
        lambda_est = BASELINES["team_ht_lambda"]
        normalized_weights = {k: 0 for k in custom_weights}
    else:
        total_active = sum(active_weights.values())
        normalized_weights = {
            key: (active_weights.get(key, 0.0) / total_active) if total_active > 0 else 0.0
            for key in custom_weights
        }
        lambda_est = weighted_arithmetic_and_geometric_mean(available_values, {k: v for k, v in normalized_weights.items() if k in available_values})

    completeness = float(np.mean(completeness_scores) * 100) if completeness_scores else 0.0
    lambda_est = clamp(lambda_est, BASELINES["min_lambda"], BASELINES["max_lambda"])

    return {
        "lambda": lambda_est,
        "components": component_results,
        "weights_used": normalized_weights,
        "data_completeness": completeness,
    }


def generate_score_matrix(lambda_home: float, lambda_away: float, max_goals: int = BASELINES["matrix_max_goals"]) -> pd.DataFrame:
    """Generate a score probability matrix with independent Poisson assumptions."""
    matrix = []
    for h in range(max_goals + 1):
        row = []
        for a in range(max_goals + 1):
            prob = poisson_probability(lambda_home, h) * poisson_probability(lambda_away, a)
            row.append(prob)
        matrix.append(row)
    df = pd.DataFrame(matrix, index=list(range(max_goals + 1)), columns=list(range(max_goals + 1)))
    return df


def calculate_total_goals_probability(matrix: pd.DataFrame) -> Dict[str, float]:
    """Compute first-half total goals probabilities from score matrix."""
    p_00 = float(matrix.loc[0, 0]) if 0 in matrix.index and 0 in matrix.columns else 0.0
    p_10 = float(matrix.loc[1, 0]) if 1 in matrix.index and 0 in matrix.columns else 0.0
    p_01 = float(matrix.loc[0, 1]) if 0 in matrix.index and 1 in matrix.columns else 0.0
    p_under_15 = p_00 + p_10 + p_01
    p_over_05 = 1 - p_00
    p_over_15 = 1 - p_under_15
    return {
        "over_0_5": clamp(p_over_05, 0.0, 1.0),
        "over_1_5": clamp(p_over_15, 0.0, 1.0),
        "under_1_5": clamp(p_under_15, 0.0, 1.0),
    }


def rank_scores(matrix: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Flatten score matrix and rank outcomes by probability."""
    rows = []
    for home_goals in matrix.index:
        for away_goals in matrix.columns:
            rows.append({
                "Score": f"{home_goals}-{away_goals}",
                "Probability": float(matrix.loc[home_goals, away_goals]),
                "home_goals": int(home_goals),
                "away_goals": int(away_goals),
            })
    ranked = pd.DataFrame(rows).sort_values("Probability", ascending=False).reset_index(drop=True)
    return ranked.head(top_n)


def calculate_confidence(
    data_completeness: float,
    weights_used_home: Dict[str, float],
    weights_used_away: Dict[str, float],
    top_scores: pd.DataFrame,
    lambda_home: float,
    lambda_away: float,
) -> Dict[str, float]:
    """Compute a confidence indicator without implying certainty."""
    completeness_score = clamp(data_completeness / 100.0, 0.0, 1.0)

    home_weight_vec = np.array(list(weights_used_home.values()), dtype=float)
    away_weight_vec = np.array(list(weights_used_away.values()), dtype=float)
    alignment = 1.0 - (np.abs(home_weight_vec - away_weight_vec).mean() if len(home_weight_vec) else 0.35)
    coherence_score = clamp(alignment, 0.0, 1.0)

    if len(top_scores) >= 2:
        gap = float(top_scores.iloc[0]["Probability"] - top_scores.iloc[1]["Probability"])
    else:
        gap = 0.0
    separation_score = clamp(gap / 0.12, 0.0, 1.0)

    total_lambda = lambda_home + lambda_away
    balance_gap = abs(lambda_home - lambda_away)
    stability_score = clamp(1 - abs(total_lambda - 1.25) / 2.5 - balance_gap / 3.0, 0.0, 1.0)

    confidence = (
        0.35 * completeness_score
        + 0.25 * coherence_score
        + 0.20 * separation_score
        + 0.20 * stability_score
    ) * 100

    if confidence < 45:
        level = "FAIBLE"
    elif confidence < 72:
        level = "MOYEN"
    else:
        level = "ÉLEVÉ"

    return {
        "score": round(confidence, 1),
        "level": level,
        "completeness_score": completeness_score,
        "coherence_score": coherence_score,
        "separation_score": separation_score,
        "stability_score": stability_score,
    }


# ============================================================
# VALIDATION
# ============================================================
def validate_data(home_team: str, away_team: str, market_data: Dict, exact_scores: List[Dict], stats: Dict) -> Tuple[bool, List[str]]:
    """Validate market entries and minimum dataset requirements."""
    issues: List[str] = []

    if not home_team.strip():
        issues.append("Nom de l'équipe domicile manquant.")
    if not away_team.strip():
        issues.append("Nom de l'équipe extérieure manquant.")

    essential_market = {
        "+0.5 HT": market_data.get("over_0_5"),
        "+1.5 HT": market_data.get("over_1_5"),
        "-1.5 HT": market_data.get("under_1_5"),
    }
    for label, odd in essential_market.items():
        if odd is None:
            issues.append(f"Cote manquante pour {label}.")
        elif odd <= 1:
            issues.append(f"Cote invalide pour {label} : elle doit être strictement supérieure à 1.")

    valid_exact_rows = 0
    for idx, row in enumerate(exact_scores, start=1):
        score = (row.get("score") or "").strip()
        odd = row.get("odds")
        if score and odd is not None:
            parts = score.split("-")
            if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
                issues.append(f"Score exact ligne {idx} invalide. Utiliser le format X-X.")
            elif odd <= 1:
                issues.append(f"Cote du score exact ligne {idx} invalide. Elle doit être > 1.")
            else:
                valid_exact_rows += 1
    if valid_exact_rows < 5:
        issues.append("Il faut renseigner 5 lignes valides dans le marché des scores exacts HT.")

    # Minimum statistical sufficiency: first half data + at least one supporting block per team
    for side_name in ["home", "away"]:
        team_block = stats[side_name]
        team_label = "domicile" if side_name == "home" else "extérieure"

        fh_required = [
            team_block["first_half"].get("goals_scored_ht"),
            team_block["first_half"].get("goals_conceded_ht"),
            team_block["first_half"].get("avg_goals_ht"),
        ]
        if sum(v is not None for v in fh_required) < 2:
            issues.append(f"Données FIRST HALF insuffisantes pour l'équipe {team_label}.")

        form_required = [
            team_block["form"].get("recent_matches"),
            team_block["form"].get("goals_scored"),
            team_block["form"].get("goals_conceded"),
        ]
        if sum(v is not None for v in form_required) < 2:
            issues.append(f"Bloc FORM insuffisant pour l'équipe {team_label}.")

        attack_support = [team_block["attack"].get("xg"), team_block["attack"].get("shots_on_target")]
        defense_support = [team_block["defense"].get("xga"), team_block["defense"].get("shots_on_target_conceded")]
        if sum(v is not None for v in attack_support) == 0 and sum(v is not None for v in defense_support) == 0:
            issues.append(f"Au moins un appui ATTACK ou DEFENSE est nécessaire pour l'équipe {team_label}.")

    return len(issues) == 0, issues


# ============================================================
# RENDER HELPERS
# ============================================================
def render_metric_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class=\"kpi-card\">
            <div class=\"kpi-label\">{label}</div>
            <div class=\"kpi-value\">{value}</div>
            <div class=\"kpi-sub\">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status(status_text: str) -> None:
    st.markdown(f'<div class="status-pill">{status_text}</div>', unsafe_allow_html=True)


def render_sidebar(home_team: str, away_team: str) -> None:
    with st.sidebar:
        st.markdown("## ⚽ TACTICAL ANALYZER")
        st.markdown("<div class='sidebar-block'>", unsafe_allow_html=True)
        st.markdown("**MATCH**")
        st.caption(f"{home_team or 'Équipe domicile'} vs {away_team or 'Équipe extérieure'}")
        st.markdown("**MARKET**")
        st.caption("Cotes HT • Scores exacts HT")
        st.markdown("**STATISTICS**")
        st.caption("Forme • Attaque • Défense • 1re mi-temps")
        st.markdown("**MODEL**")
        st.caption("Poisson • λ domicile • λ extérieur")
        st.markdown("**RESULTS**")
        st.caption("Heatmap • Top scores • Confiance")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='sidebar-block'>", unsafe_allow_html=True)
        st.markdown("**ENGINE STATUS**")
        st.markdown("<div class='engine-online'>● ONLINE</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def render_team_form_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(6)
    recent_matches = cols[0].number_input("Matchs récents", min_value=0, step=1, key=f"{prefix}_form_matches")
    wins = cols[1].number_input("Victoires", min_value=0, step=1, key=f"{prefix}_form_wins")
    draws = cols[2].number_input("Nuls", min_value=0, step=1, key=f"{prefix}_form_draws")
    losses = cols[3].number_input("Défaites", min_value=0, step=1, key=f"{prefix}_form_losses")
    goals_scored = cols[4].number_input("Buts marqués", min_value=0.0, step=0.1, key=f"{prefix}_form_gs")
    goals_conceded = cols[5].number_input("Buts encaissés", min_value=0.0, step=0.1, key=f"{prefix}_form_gc")

    avg_scored = goals_scored / recent_matches if recent_matches else None
    avg_conceded = goals_conceded / recent_matches if recent_matches else None
    goal_diff = (goals_scored - goals_conceded) if recent_matches else None

    metric_cols = st.columns(3)
    metric_cols[0].metric("Moy. buts marqués", f"{avg_scored:.2f}" if avg_scored is not None else "—")
    metric_cols[1].metric("Moy. buts encaissés", f"{avg_conceded:.2f}" if avg_conceded is not None else "—")
    metric_cols[2].metric("Différence de buts", f"{goal_diff:.1f}" if goal_diff is not None else "—")

    return {
        "recent_matches": safe_float(recent_matches) if recent_matches != 0 else None,
        "wins": safe_float(wins) if wins != 0 else None,
        "draws": safe_float(draws) if draws != 0 else None,
        "losses": safe_float(losses) if losses != 0 else None,
        "goals_scored": safe_float(goals_scored) if goals_scored != 0 else None,
        "goals_conceded": safe_float(goals_conceded) if goals_conceded != 0 else None,
        "avg_scored": avg_scored,
        "avg_conceded": avg_conceded,
        "goal_diff": goal_diff,
    }


def render_team_attack_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(5)
    return {
        "xg": safe_float(cols[0].number_input("xG", min_value=0.0, step=0.01, key=f"{prefix}_att_xg")) or None,
        "shots": safe_float(cols[1].number_input("Tirs / match", min_value=0.0, step=0.1, key=f"{prefix}_att_shots")) or None,
        "shots_on_target": safe_float(cols[2].number_input("Tirs cadrés / match", min_value=0.0, step=0.1, key=f"{prefix}_att_sot")) or None,
        "big_chances": safe_float(cols[3].number_input("Grosses occasions", min_value=0.0, step=0.1, key=f"{prefix}_att_big")) or None,
        "conversion": safe_float(cols[4].number_input("Conversion (%)", min_value=0.0, step=0.1, key=f"{prefix}_att_conv")) or None,
    }


def render_team_defense_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(6)
    return {
        "xga": safe_float(cols[0].number_input("xGA", min_value=0.0, step=0.01, key=f"{prefix}_def_xga")) or None,
        "goals_conceded": safe_float(cols[1].number_input("Buts encaissés", min_value=0.0, step=0.1, key=f"{prefix}_def_gc")) or None,
        "shots_conceded": safe_float(cols[2].number_input("Tirs concédés", min_value=0.0, step=0.1, key=f"{prefix}_def_shots")) or None,
        "shots_on_target_conceded": safe_float(cols[3].number_input("Tirs cadrés concédés", min_value=0.0, step=0.1, key=f"{prefix}_def_sot")) or None,
        "clean_sheets": safe_float(cols[4].number_input("Clean sheets", min_value=0.0, step=0.1, key=f"{prefix}_def_cs")) or None,
        "errors_leading_goal": safe_float(cols[5].number_input("Erreurs menant à un but", min_value=0.0, step=0.1, key=f"{prefix}_def_err")) or None,
    }


def render_team_first_half_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    top = st.columns(3)
    bottom = st.columns(4)
    return {
        "goals_scored_ht": safe_float(top[0].number_input("Buts marqués HT", min_value=0.0, step=0.01, key=f"{prefix}_fh_scored")) or None,
        "goals_conceded_ht": safe_float(top[1].number_input("Buts encaissés HT", min_value=0.0, step=0.01, key=f"{prefix}_fh_conceded")) or None,
        "avg_goals_ht": safe_float(top[2].number_input("Moyenne de buts HT", min_value=0.0, step=0.01, key=f"{prefix}_fh_avg")) or None,
        "freq_0_0": safe_float(bottom[0].number_input("Fréquence 0-0 HT (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_fh_00")) or None,
        "freq_1_0": safe_float(bottom[1].number_input("Fréquence 1-0 HT (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_fh_10")) or None,
        "freq_0_1": safe_float(bottom[2].number_input("Fréquence 0-1 HT (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_fh_01")) or None,
        "freq_1_1": safe_float(bottom[3].number_input("Fréquence 1-1 HT (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_fh_11")) or None,
    }


def render_home_away_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(4)
    return {
        "goals_scored": safe_float(cols[0].number_input("Buts marqués", min_value=0.0, step=0.01, key=f"{prefix}_ha_scored")) or None,
        "goals_conceded": safe_float(cols[1].number_input("Buts encaissés", min_value=0.0, step=0.01, key=f"{prefix}_ha_conceded")) or None,
        "win_rate": safe_float(cols[2].number_input("Taux de victoire (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_ha_win")) or None,
        "draw_rate": safe_float(cols[3].number_input("Taux de nul (%)", min_value=0.0, max_value=100.0, step=0.1, key=f"{prefix}_ha_draw")) or None,
    }


def render_context_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(6)
    return {
        "importance": safe_float(cols[0].slider("Importance du match", 0, 10, 5, key=f"{prefix}_ctx_importance")),
        "ranking": safe_float(cols[1].number_input("Classement", min_value=0, step=1, key=f"{prefix}_ctx_rank")) or None,
        "season_objective": safe_float(cols[2].slider("Objectif de saison", 0, 10, 5, key=f"{prefix}_ctx_objective")),
        "fatigue": safe_float(cols[3].slider("Fatigue", 0, 10, 5, key=f"{prefix}_ctx_fatigue")),
        "recent_schedule": safe_float(cols[4].slider("Calendrier récent", 0, 10, 5, key=f"{prefix}_ctx_schedule")),
        "home_advantage": safe_float(cols[5].slider("Avantage domicile", 0, 10, 7 if prefix == 'home' else 4, key=f"{prefix}_ctx_home_adv")),
    }


def render_squad_inputs(prefix: str, title: str) -> Dict:
    st.markdown(f"**{title}**")
    cols = st.columns(5)
    return {
        "absences": safe_float(cols[0].number_input("Absences", min_value=0.0, step=1.0, key=f"{prefix}_sq_abs")) or None,
        "suspensions": safe_float(cols[1].number_input("Suspensions", min_value=0.0, step=1.0, key=f"{prefix}_sq_susp")) or None,
        "injuries": safe_float(cols[2].number_input("Blessures", min_value=0.0, step=1.0, key=f"{prefix}_sq_inj")) or None,
        "rotation_probable": safe_float(cols[3].slider("Rotation probable", 0, 10, 5, key=f"{prefix}_sq_rot")),
        "key_players_unavailable": safe_float(cols[4].number_input("Joueurs importants indisponibles", min_value=0.0, step=1.0, key=f"{prefix}_sq_key")) or None,
    }


def build_heatmap(matrix: pd.DataFrame) -> go.Figure:
    text = [[f"{value * 100:.1f}%" for value in row] for row in matrix.values]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.values * 100,
            x=matrix.columns,
            y=matrix.index,
            text=text,
            texttemplate="%{text}",
            colorscale=[
                [0.0, "#08111e"],
                [0.25, "#10355e"],
                [0.50, "#1771a8"],
                [0.75, "#1fd29a"],
                [1.0, "#d7fff1"],
            ],
            colorbar=dict(title="Probabilité %"),
            hovertemplate="Domicile %{y} - %{x} Extérieur<br>%{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="MATRICE DES SCORES — FIRST HALF",
        xaxis_title="Buts équipe extérieure",
        yaxis_title="Buts équipe domicile",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=20, t=55, b=40),
        height=520,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def build_market_comparison_dataframe(model_totals: Dict[str, float], market_data: Dict) -> pd.DataFrame:
    rows = []
    labels = {
        "over_0_5": "+0.5 HT",
        "over_1_5": "+1.5 HT",
        "under_1_5": "-1.5 HT",
    }
    for key, label in labels.items():
        market_prob = calculate_implied_probability(market_data.get(key))
        model_prob = model_totals.get(key)
        if market_prob is not None and model_prob is not None:
            rows.append({
                "Marché": label,
                "Modèle": model_prob * 100,
                "Marché implicite": market_prob * 100,
                "Écart": (model_prob - market_prob) * 100,
            })
    return pd.DataFrame(rows)


def build_final_report(
    home_team: str,
    away_team: str,
    lambda_home: float,
    lambda_away: float,
    market_data: Dict,
    model_totals: Dict,
    top_scores: pd.DataFrame,
    confidence: Dict,
) -> str:
    def fmt_pct(value: Optional[float]) -> str:
        return f"{value * 100:.1f} %" if value is not None else "—"

    report = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MATCH INTELLIGENCE REPORT

{home_team} vs {away_team}

FIRST HALF

λ domicile : {lambda_home:.2f}
λ extérieur : {lambda_away:.2f}
λ total : {lambda_home + lambda_away:.2f}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MARKET

+0.5 HT
Cote : {market_data.get('over_0_5', 0):.2f}
Marché : {fmt_pct(calculate_implied_probability(market_data.get('over_0_5')))}
Modèle : {fmt_pct(model_totals.get('over_0_5'))}

+1.5 HT
Cote : {market_data.get('over_1_5', 0):.2f}
Marché : {fmt_pct(calculate_implied_probability(market_data.get('over_1_5')))}
Modèle : {fmt_pct(model_totals.get('over_1_5'))}

-1.5 HT
Cote : {market_data.get('under_1_5', 0):.2f}
Marché : {fmt_pct(calculate_implied_probability(market_data.get('under_1_5')))}
Modèle : {fmt_pct(model_totals.get('under_1_5'))}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TOP FIRST HALF SCORES

1. {top_scores.iloc[0]['Score']} → {top_scores.iloc[0]['Probability'] * 100:.1f} %
2. {top_scores.iloc[1]['Score']} → {top_scores.iloc[1]['Probability'] * 100:.1f} %
3. {top_scores.iloc[2]['Score']} → {top_scores.iloc[2]['Probability'] * 100:.1f} %
4. {top_scores.iloc[3]['Score']} → {top_scores.iloc[3]['Probability'] * 100:.1f} %
5. {top_scores.iloc[4]['Score']} → {top_scores.iloc[4]['Probability'] * 100:.1f} %

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 TWO PRIMARY MODEL SCENARIOS

01 — {top_scores.iloc[0]['Score']}
{top_scores.iloc[0]['Probability'] * 100:.1f} %

02 — {top_scores.iloc[1]['Score']}
{top_scores.iloc[1]['Probability'] * 100:.1f} %

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL CONFIDENCE

{confidence['score']:.1f} %
Niveau : {confidence['level']}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DISCLAIMER :

"Les probabilités sont des estimations statistiques basées sur les données
fournies. Elles ne garantissent pas le résultat réel du match."
"""
    return report.strip()


# ============================================================
# MAIN DASHBOARD
# ============================================================
def render_dashboard() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "analysis_status" not in st.session_state:
        st.session_state.analysis_status = STATUS_WAITING
    if "show_explanation" not in st.session_state:
        st.session_state.show_explanation = False

    st.markdown(
        """
        <div class="header-shell">
            <div class="hero-title">⚽ TACTICAL FOOTBALL ANALYZER</div>
            <div class="hero-subtitle">FIRST HALF STATISTICAL INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    header_container = st.container()
    with header_container:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">MATCH ANALYSIS</div>', unsafe_allow_html=True)
        team_cols = st.columns(2)
        home_team = team_cols[0].text_input("ÉQUIPE DOMICILE", placeholder="Ex. Paris Saint-Germain")
        away_team = team_cols[1].text_input("ÉQUIPE EXTÉRIEURE", placeholder="Ex. Olympique de Marseille")
        render_status(st.session_state.analysis_status)
        initialize = st.button("INITIALISER L'ANALYSE")
        st.markdown('</div>', unsafe_allow_html=True)

    render_sidebar(home_team, away_team)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">MARKET DATA — FIRST HALF</div>', unsafe_allow_html=True)
    market_cols = st.columns(3)
    odd_over_05 = market_cols[0].number_input("Plus de 0.5 but — Cote", min_value=0.0, step=0.01, format="%.2f")
    odd_over_15 = market_cols[1].number_input("Plus de 1.5 but — Cote", min_value=0.0, step=0.01, format="%.2f")
    odd_under_15 = market_cols[2].number_input("Moins de 1.5 but — Cote", min_value=0.0, step=0.01, format="%.2f")

    market_data = {
        "over_0_5": safe_float(odd_over_05) if odd_over_05 != 0 else None,
        "over_1_5": safe_float(odd_over_15) if odd_over_15 != 0 else None,
        "under_1_5": safe_float(odd_under_15) if odd_under_15 != 0 else None,
    }

    prob_cols = st.columns(3)
    for idx, (label, key) in enumerate([("+0.5 HT", "over_0_5"), ("+1.5 HT", "over_1_5"), ("-1.5 HT", "under_1_5")]):
        implied = calculate_implied_probability(market_data[key])
        prob_cols[idx].metric(label, f"{implied * 100:.2f}%" if implied is not None else "—")
    st.caption("Probabilité implicite brute — marge du marché non retirée.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">FIRST HALF EXACT SCORE MARKET</div>', unsafe_allow_html=True)
    exact_score_rows = []
    for i in range(5):
        row_cols = st.columns([1.2, 1.0])
        score = row_cols[0].text_input(f"Score #{i+1}", placeholder="Ex. 1-0", key=f"score_row_{i}")
        odds = row_cols[1].number_input(f"Cote #{i+1}", min_value=0.0, step=0.01, format="%.2f", key=f"odd_row_{i}")
        exact_score_rows.append({
            "score": score,
            "odds": safe_float(odds) if odds != 0 else None,
        })

    exact_market_table = []
    for row in exact_score_rows:
        prob = calculate_implied_probability(row["odds"])
        exact_market_table.append({
            "SCORE": row["score"] or "—",
            "COTE": row["odds"] if row["odds"] is not None else np.nan,
            "PROBABILITÉ IMPLICITE": prob * 100 if prob is not None else np.nan,
        })

    exact_market_df = pd.DataFrame(exact_market_table)
    if not exact_market_df.empty:
        sort_key = exact_market_df["COTE"].fillna(999999)
        exact_market_df = exact_market_df.assign(_sort=sort_key).sort_values("_sort").drop(columns="_sort")
        st.dataframe(
            exact_market_df.style.format({
                "COTE": "{:.2f}",
                "PROBABILITÉ IMPLICITE": "{:.2f}%",
            }, na_rep="—"),
            use_container_width=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    tabs = st.tabs(["FORM", "ATTACK", "DEFENSE", "FIRST HALF", "HOME/AWAY", "CONTEXT", "SQUAD"])

    stats = {
        "home": {"home_away": {"home": {}, "away": {}}, "context": {}, "squad": {}},
        "away": {"home_away": {"home": {}, "away": {}}, "context": {}, "squad": {}},
    }

    with tabs[0]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["form"] = render_team_form_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["form"] = render_team_form_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[1]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["attack"] = render_team_attack_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["attack"] = render_team_attack_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[2]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["defense"] = render_team_defense_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["defense"] = render_team_defense_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[3]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("<span class='badge badge-cyan'>PRIORITAIRE</span>", unsafe_allow_html=True)
        stats["home"]["first_half"] = render_team_first_half_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["first_half"] = render_team_first_half_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[4]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["home_away"]["home"] = render_home_away_inputs("home_home", "Équipe domicile — statistiques à domicile")
        st.markdown("---")
        stats["away"]["home_away"]["away"] = render_home_away_inputs("away_away", "Équipe extérieure — statistiques à l'extérieur")
        # Optional mirrored slots for internal consistency
        stats["home"]["home_away"]["away"] = stats["home"]["home_away"]["home"]
        stats["away"]["home_away"]["home"] = stats["away"]["home_away"]["away"]
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[5]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["context"] = render_context_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["context"] = render_context_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[6]:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        stats["home"]["squad"] = render_squad_inputs("home", "Équipe domicile")
        st.markdown("---")
        stats["away"]["squad"] = render_squad_inputs("away", "Équipe extérieure")
        st.markdown('</div>', unsafe_allow_html=True)

    if initialize:
        st.session_state.analysis_status = STATUS_PROGRESS
        render_status(st.session_state.analysis_status)
        valid, issues = validate_data(home_team, away_team, market_data, exact_score_rows, stats)

        if not valid:
            st.session_state.analysis_status = STATUS_WAITING
            st.error("⚠️ DATA INSUFFICIENT")
            for issue in issues:
                st.write(f"- {issue}")
            return

        with st.spinner("Analyse statistique en cours..."):
            time.sleep(0.6)

        home_result = calculate_lambda(stats["home"], stats["away"], side="home")
        away_result = calculate_lambda(stats["away"], stats["home"], side="away")

        lambda_home = home_result["lambda"]
        lambda_away = away_result["lambda"]
        total_completeness = (home_result["data_completeness"] + away_result["data_completeness"]) / 2

        matrix = generate_score_matrix(lambda_home, lambda_away)
        totals = calculate_total_goals_probability(matrix)
        top_scores = rank_scores(matrix, top_n=5)
        confidence = calculate_confidence(
            total_completeness,
            home_result["weights_used"],
            away_result["weights_used"],
            top_scores,
            lambda_home,
            lambda_away,
        )

        st.session_state.analysis_status = STATUS_COMPLETE
        render_status(st.session_state.analysis_status)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">ANALYSIS OVERVIEW</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpi-grid">', unsafe_allow_html=True)
        cols = st.columns(5)
        with cols[0]:
            render_metric_card("λ domicile", f"{lambda_home:.2f}", "Estimation du modèle")
        with cols[1]:
            render_metric_card("λ extérieur", f"{lambda_away:.2f}", "Estimation du modèle")
        with cols[2]:
            render_metric_card("λ total", f"{(lambda_home + lambda_away):.2f}", "Première période")
        with cols[3]:
            render_metric_card("Data completeness", f"{total_completeness:.1f}%", "Pondérations renormalisées")
        with cols[4]:
            render_metric_card("Model confidence", f"{confidence['score']:.1f}%", confidence["level"])
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">MARKET VS MODEL — FIRST HALF TOTAL GOALS</div>', unsafe_allow_html=True)
        comparison_df = build_market_comparison_dataframe(totals, market_data)
        st.dataframe(
            comparison_df.style.format({
                "Modèle": "{:.2f}%",
                "Marché implicite": "{:.2f}%",
                "Écart": "{:+.2f} pts",
            }),
            use_container_width=True,
        )
        st.caption("Différence entre le modèle et le marché.")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.plotly_chart(build_heatmap(matrix), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">TOP 5 FIRST HALF SCORE PROBABILITIES</div>', unsafe_allow_html=True)
        top_cols = st.columns(5)
        for idx, (_, row) in enumerate(top_scores.iterrows()):
            with top_cols[idx]:
                render_metric_card(f"#{idx + 1} Score", row["Score"], f"{row['Probability'] * 100:.1f}%")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 FIRST HALF MODEL OUTPUT</div>', unsafe_allow_html=True)
        scenario_cols = st.columns(2)
        for idx in range(2):
            row = top_scores.iloc[idx]
            score = row["Score"]
            probability = row["Probability"] * 100
            justification = (
                "Soutenu principalement par la combinaison du λ offensif, de la fréquence historique de buts en première période "
                "et des données défensives."
            )
            with scenario_cols[idx]:
                st.markdown(
                    f"""
                    <div class="scenario-card">
                        <div class="scenario-rank">SCÉNARIO {idx + 1:02d}</div>
                        <div class="scenario-score">{score}</div>
                        <div class="scenario-prob">MODÈLE — {probability:.1f}%</div>
                        <div class="small-note">{justification}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">MODEL CONFIDENCE</div>', unsafe_allow_html=True)
        progress_cols = st.columns(4)
        progress_cols[0].metric("Niveau", confidence["level"])
        progress_cols[1].metric("Complétude", f"{confidence['completeness_score'] * 100:.1f}%")
        progress_cols[2].metric("Cohérence", f"{confidence['coherence_score'] * 100:.1f}%")
        progress_cols[3].metric("Stabilité", f"{confidence['stability_score'] * 100:.1f}%")
        st.progress(confidence["score"] / 100)
        st.caption("Cet indicateur synthétise la qualité des données, la cohérence interne du modèle et la stabilité des paramètres. Il ne constitue jamais une garantie.")
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🔍 VIEW MODEL EXPLANATION"):
            st.session_state.show_explanation = not st.session_state.show_explanation

        if st.session_state.show_explanation:
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">MODEL EXPLANATION</div>', unsafe_allow_html=True)
            explanation_labels = {
                "recent_form": "Forme récente",
                "attack": "Attaque",
                "defense": "Défense",
                "first_half": "Première période",
                "home_away": "Domicile / extérieur",
                "context_squad": "Contexte / effectif",
            }
            merged_weights = {
                key: (home_result["weights_used"].get(key, 0) + away_result["weights_used"].get(key, 0)) / 2
                for key in MODEL_WEIGHTS
            }
            for key, label in explanation_labels.items():
                pct = merged_weights.get(key, 0) * 100
                st.write(f"**{label}** — {pct:.1f}%")
                st.progress(min(max(pct / 100, 0), 1))
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">MATCH INTELLIGENCE REPORT</div>', unsafe_allow_html=True)
        final_report = build_final_report(
            home_team=home_team,
            away_team=away_team,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
            market_data=market_data,
            model_totals=totals,
            top_scores=top_scores,
            confidence=confidence,
        )
        st.markdown(f'<div class="report-box">{final_report}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.warning(
            "Les probabilités affichées sont des estimations du modèle fondées sur les données saisies. "
            "Elles ne garantissent jamais le résultat réel du match."
        )

    else:
        st.info("Initialisez l'analyse pour lancer le moteur statistique de première période.")


if __name__ == "__main__":
    render_dashboard()
