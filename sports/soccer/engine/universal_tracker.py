"""
sports/soccer/engine/universal_tracker.py
========================================================================================
Institutional Universal Soccer Domain & State Tracker (Audited & Repaired):
- Fixes inverted promoted-team Elo initialization bug (now properly seeds the first
  `initial_league_size` teams at `base_elo=1500.0` before initializing subsequent newly
  promoted entrants at `promoted_elo=1385.0`).
- Implements season-boundary Elo mean reversion (25% reversion after off-season breaks
  >= 45 days) to eliminate stale historical rating drift.
- Implements opponent-adjusted attack/defense EWMA updates so scoring against elite
  defenses carries greater signal than scoring against bottom-table sides.
- Enforces Law 4 rest day saturation ceiling (capped at 9.0 days, default 7.0).
- Supports cross-competition 'Metabolic Shadow' calendars.
- Strict pre-match chronological state replay with zero target leakage.
========================================================================================
"""

import math
import numpy as np
import pandas as pd

UNIVERSAL_FEATURE_COLS = [
    'elo_diff', 'elo_home', 'elo_away',
    'base_h', 'base_a',
    'att_diff', 'def_diff',
    'form_diff', 'rest_diff',
    'h_att', 'h_def', 'a_att', 'a_def',
    'h_form', 'a_form',
    'h_rest', 'a_rest',
    'h_volatility', 'a_volatility',
    'h_sh_ratio', 'a_sh_ratio'
]


class UniversalDomainTracker:
    def __init__(
        self,
        base_elo: float = 1500.0,
        promoted_elo: float = 1385.0,
        initial_league_size: int = 20,
        season_reversion: float = 0.25,
        k_factor: float = 20.0,
        home_advantage: float = 65.0,
        decay_alpha: float = 0.12,
        league_avg_goals: float = 1.40,
        cross_comp_calendar: dict[str, list[pd.Timestamp]] | None = None
    ):
        self.base_elo = base_elo
        self.promoted_elo = promoted_elo
        self.initial_league_size = initial_league_size
        self.season_reversion = season_reversion
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.decay_alpha = decay_alpha
        self.league_avg_goals = league_avg_goals
        self.cross_comp_calendar = cross_comp_calendar or {}

        self.elo: dict[str, float] = {}
        self.last_date: dict[str, pd.Timestamp] = {}
        self.att: dict[str, float] = {}
        self.def_: dict[str, float] = {}
        self.form: dict[str, float] = {}
        self.volatility: dict[str, list[int]] = {}
        self.sh_goals_scored: dict[str, list[int]] = {}
        self.known_teams: set[str] = set()

    def _ensure_team(self, team: str, current_date: pd.Timestamp | None = None):
        if team not in self.elo:
            # First `initial_league_size` teams start at base_elo (1500);
            # newly entering promoted teams start at calibrated relegation prior (1385).
            init_elo = self.promoted_elo if len(self.known_teams) >= self.initial_league_size else self.base_elo
            self.elo[team] = init_elo
            self.att[team] = 0.90 if init_elo == self.promoted_elo else 1.00
            self.def_[team] = 1.10 if init_elo == self.promoted_elo else 1.00
            self.form[team] = 0.00
            self.volatility[team] = []
            self.sh_goals_scored[team] = []
            self.known_teams.add(team)
        elif current_date is not None and team in self.last_date:
            gap_days = (current_date - self.last_date[team]).days
            if gap_days >= 45:
                # Season-boundary mean reversion (prevents multi-year drift & captures summer transfer turnover)
                r = self.season_reversion
                self.elo[team] = (1.0 - r) * self.elo[team] + r * self.base_elo
                self.att[team] = (1.0 - r) * self.att[team] + r * 1.00
                self.def_[team] = (1.0 - r) * self.def_[team] + r * 1.00

    def get_rest_days(self, team: str, current_date: pd.Timestamp) -> float:
        """
        Computes days of rest since last match (including cross-competition Metabolic Shadow),
        capped at 9.0 days per Law 4 (recovery saturation plateau).
        """
        last_dt = self.last_date.get(team, None)

        if team in self.cross_comp_calendar:
            comp_dates = self.cross_comp_calendar[team]
            prior_dates = [d for d in comp_dates if d < current_date]
            if prior_dates:
                most_recent_comp = max(prior_dates)
                if last_dt is None or most_recent_comp > last_dt:
                    last_dt = most_recent_comp

        if last_dt is None:
            return 7.0
        days = (current_date - last_dt).days
        return float(np.clip(days, 1.0, 9.0))

    def compute_features(self, home: str, away: str, match_date: pd.Timestamp) -> dict:
        """Computes pre-match features strictly BEFORE updating match outcome state."""
        self._ensure_team(home, match_date)
        self._ensure_team(away, match_date)

        h_elo = self.elo[home]
        a_elo = self.elo[away]
        elo_diff = (h_elo + self.home_advantage) - a_elo

        h_rest = self.get_rest_days(home, match_date)
        a_rest = self.get_rest_days(away, match_date)
        rest_diff = h_rest - a_rest

        h_att = self.att[home]
        h_def = self.def_[home]
        a_att = self.att[away]
        a_def = self.def_[away]

        att_diff = h_att - a_att
        def_diff = a_def - h_def

        h_form = self.form[home]
        a_form = self.form[away]
        form_diff = h_form - a_form

        base_h = float(np.clip(self.league_avg_goals * h_att * a_def * 1.12, 0.35, 4.5))
        base_a = float(np.clip(self.league_avg_goals * a_att * h_def * 0.88, 0.25, 4.0))

        h_vol = float(np.std(self.volatility[home])) if len(self.volatility[home]) >= 3 else 1.0
        a_vol = float(np.std(self.volatility[away])) if len(self.volatility[away]) >= 3 else 1.0

        h_sh = float(np.mean(self.sh_goals_scored[home])) if self.sh_goals_scored[home] else 0.5
        a_sh = float(np.mean(self.sh_goals_scored[away])) if self.sh_goals_scored[away] else 0.5

        return {
            'elo_diff': elo_diff, 'elo_home': h_elo, 'elo_away': a_elo,
            'base_h': base_h, 'base_a': base_a,
            'att_diff': att_diff, 'def_diff': def_diff,
            'form_diff': form_diff, 'rest_diff': rest_diff,
            'h_att': h_att, 'h_def': h_def, 'a_att': a_att, 'a_def': a_def,
            'h_form': h_form, 'a_form': a_form,
            'h_rest': h_rest, 'a_rest': a_rest,
            'h_volatility': h_vol, 'a_volatility': a_vol,
            'h_sh_ratio': h_sh, 'a_sh_ratio': a_sh
        }

    def update(
        self,
        home: str,
        away: str,
        match_date: pd.Timestamp,
        h_goals: int,
        a_goals: int,
        sh_h: int = 0,
        sh_a: int = 0
    ):
        """Updates internal rating state POST-MATCH via opponent-adjusted recursive EWMA."""
        self._ensure_team(home, match_date)
        self._ensure_team(away, match_date)

        # 1. Elo Update
        h_elo = self.elo[home]
        a_elo = self.elo[away]
        dr = (h_elo + self.home_advantage) - a_elo
        e_h = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
        e_a = 1.0 - e_h

        if h_goals > a_goals:
            s_h, s_a = 1.0, 0.0
        elif h_goals == a_goals:
            s_h, s_a = 0.5, 0.5
        else:
            s_h, s_a = 0.0, 1.0

        mov = math.log(max(1, abs(h_goals - a_goals)) + 1.0)
        self.elo[home] = h_elo + self.k_factor * mov * (s_h - e_h)
        self.elo[away] = a_elo + self.k_factor * mov * (s_a - e_a)

        # 2. Opponent-Adjusted Attack & Defense EWMA Updates
        alpha = self.decay_alpha
        prev_h_att, prev_h_def = self.att[home], self.def_[home]
        prev_a_att, prev_a_def = self.att[away], self.def_[away]

        # Adjust observed goals by venue multiplier and opponent strength (clamped to prevent explosion)
        obs_h_att = float(np.clip(h_goals / max(0.35, self.league_avg_goals * 1.12 * prev_a_def), 0.15, 3.0))
        obs_a_def = float(np.clip(h_goals / max(0.35, self.league_avg_goals * 1.12 * prev_h_att), 0.15, 3.0))
        obs_a_att = float(np.clip(a_goals / max(0.35, self.league_avg_goals * 0.88 * prev_h_def), 0.15, 3.0))
        obs_h_def = float(np.clip(a_goals / max(0.35, self.league_avg_goals * 0.88 * prev_a_att), 0.15, 3.0))

        self.att[home] = float(np.clip((1.0 - alpha) * prev_h_att + alpha * obs_h_att, 0.35, 2.8))
        self.def_[away] = float(np.clip((1.0 - alpha) * prev_a_def + alpha * obs_a_def, 0.35, 2.8))
        self.att[away] = float(np.clip((1.0 - alpha) * prev_a_att + alpha * obs_a_att, 0.35, 2.8))
        self.def_[home] = float(np.clip((1.0 - alpha) * prev_h_def + alpha * obs_h_def, 0.35, 2.8))

        # 3. Form Updates
        points_h = 3.0 if h_goals > a_goals else (1.0 if h_goals == a_goals else 0.0)
        points_a = 3.0 if a_goals > h_goals else (1.0 if a_goals == h_goals else 0.0)
        self.form[home] = 0.75 * self.form[home] + 0.25 * points_h
        self.form[away] = 0.75 * self.form[away] + 0.25 * points_a

        # 4. Volatility & Second Half Histories
        self.volatility[home].append(h_goals + a_goals)
        if len(self.volatility[home]) > 10:
            self.volatility[home].pop(0)
        self.volatility[away].append(h_goals + a_goals)
        if len(self.volatility[away]) > 10:
            self.volatility[away].pop(0)

        self.sh_goals_scored[home].append(sh_h)
        if len(self.sh_goals_scored[home]) > 10:
            self.sh_goals_scored[home].pop(0)
        self.sh_goals_scored[away].append(sh_a)
        if len(self.sh_goals_scored[away]) > 10:
            self.sh_goals_scored[away].pop(0)

        self.last_date[home] = match_date
        self.last_date[away] = match_date
