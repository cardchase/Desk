"""
sports/soccer/engine/competition_registry.py
========================================================================================
Authoritative 54-Competition Green Tier Registry & Gatekeeper (Single Source of Truth)
========================================================================================
Derived directly from `Core Marquee & Secondary List` in:
  `sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx`

Enforces:
  1. Exact Country + Competition whitelist resolution (supports OddsPortal season-suffixed
     and sponsor-suffixed labels such as `Serie A 2020/2021`, `Serie A Betano 2025`,
     `LaLiga EA Sports`, `Bundesliga 2025/2026`).
  2. Hard rejection (`None`) of Youth (`U18`, `U19`, `U20`, `U21`, `U23`, `Premier League 2`),
     Women, Reserve, Amateur/Regional (`Southern Premier League`, `Northern Premier League`,
     `Serie D`, `Torneo Federal`), Domestic Cups (`FA Cup`, `EFL Cup`, `DFB Pokal`,
     `Coppa Italia`, `Coupe de France`, `Copa del Rey`, `KNVB Beker`), and explicitly
     excluded closed-franchise leagues (`USA / MLS`).
  3. Structural metadata (`calendar_type`, `expected_teams`, `max_ordered_meetings`,
     `min_year`, `allow_shootout_regulation`) for FDUK-free `/h2h/` bleed purging.
========================================================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CompetitionSpec:
    league_key: str
    country: str
    display_name: str
    category: str                      # "Tier 1", "Tier 2", "Continental"
    region_folder: str
    league_folder: str
    allowed_comp_regexes: Tuple[str, ...]
    calendar_type: str                 # "europe_winter" | "calendar_year" | "continental"
    expected_teams: Optional[int]      # None when league size changed across modern seasons or continental
    max_ordered_meetings: int          # Max regular-season (Home, Away) meetings per season (1 = double RR)
    min_year: int = 2012
    allow_shootout_regulation: bool = False  # True for J1/J2 (2026 Vision League 90m ties settled by PKs)

    @property
    def league_id(self) -> str:
        return self.league_key


# Hard exclusion tokens — ANY competition containing these tokens is NON-GREEN (unless explicitly matched)
NON_GREEN_DISQUALIFIERS = re.compile(
    r"\b("
    r"women|woman|feminine|femenina|femminile|frauen|vrouwen|damallsvenskan|ladies|"
    r"u17|u18|u19|u20|u21|u22|u23|youth|junior|juniors|reserves|reserve|amateur|development|"
    r"premier league 2|premier league cup|southern premier|northern premier|isthmian|"
    r"fa cup|efl cup|carabao|community shield|trophy|dfb pokal|coppa italia|supercoppa|"
    r"coupe de france|coupe de la ligue|copa del rey|knvb beker|taca de portugal|"
    r"emperor cup|levain cup|emperors cup|scottish cup|liga pokal|"
    r"serie c|serie d|liga 3|3\. liga|national league|league one|league two|"
    r"torneo federal|primera b|primera c|primera d|mls|major league soccer|friendly|friendlies"
    r")\b",
    flags=re.IGNORECASE,
)


def _yr_pat(base: str) -> str:
    """Matches exact competition name with optional sponsor or YYYY / YYYY/YYYY suffix."""
    return rf"^{base}(?:\s+20\d{{2}}(?:/20\d{{2}}|/\d{{2}})?)?$"


GREEN_54_LIST: List[CompetitionSpec] = [
    # --- 24 TIER 1 TOP-FLIGHT LEAGUES ---
    CompetitionSpec("premier_league", "England", "English Premier League", "Tier 1", "england", "premier_league", (_yr_pat("premier league"),), "europe_winter", 20, 1, 2013),
    CompetitionSpec("serie_a", "Italy", "Italy Serie A", "Tier 1", "italy", "serie_a", (_yr_pat("serie a"),), "europe_winter", 20, 1, 2013),
    CompetitionSpec("bundesliga", "Germany", "German Bundesliga", "Tier 1", "germany", "bundesliga", (_yr_pat("bundesliga"),), "europe_winter", 18, 1, 2013),
    CompetitionSpec("ligue_1", "France", "France Ligue 1", "Tier 1", "france", "ligue_1", (_yr_pat("ligue 1"), _yr_pat("ligue 1 mcdonald's")), "europe_winter", None, 1, 2013),
    CompetitionSpec("spain_laliga", "Spain", "Spain LaLiga", "Tier 1", "spain", "laliga", (_yr_pat("laliga"), _yr_pat("la liga"), _yr_pat("laliga ea sports"), _yr_pat("primera division")), "europe_winter", 20, 1, 2013),
    CompetitionSpec("eredivisie", "Netherlands", "Netherlands Eredivisie", "Tier 1", "netherlands", "eredivisie", (_yr_pat("eredivisie"),), "europe_winter", 18, 1, 2013),
    CompetitionSpec("portugal_liga_portugal", "Portugal", "Portugal Liga Portugal", "Tier 1", "portugal", "liga_portugal", (_yr_pat("liga portugal"), _yr_pat("liga portugal betclic"), _yr_pat("primeira liga")), "europe_winter", 18, 1, 2014),
    CompetitionSpec("belgium_jupiler_pro_league", "Belgium", "Belgium Jupiler Pro League", "Tier 1", "belgium", "jupiler_pro_league", (_yr_pat("jupiler pro league"), _yr_pat("pro league")), "europe_winter", None, 2, 2014),
    CompetitionSpec("scotland_premiership", "Scotland", "Scotland Premiership", "Tier 1", "scotland", "premiership", (_yr_pat("premiership"),), "europe_winter", 12, 2, 2014),
    CompetitionSpec("turkey_super_lig", "Turkey", "Turkey Super Lig", "Tier 1", "turkey", "super_lig", (_yr_pat("super lig"),), "europe_winter", None, 1, 2014),
    CompetitionSpec("austria_bundesliga", "Austria", "Austria Bundesliga", "Tier 1", "austria", "bundesliga", (_yr_pat("bundesliga"),), "europe_winter", 12, 2, 2014),
    CompetitionSpec("switzerland_super_league", "Switzerland", "Switzerland Super League", "Tier 1", "switzerland", "super_league", (_yr_pat("super league"),), "europe_winter", None, 2, 2014),
    CompetitionSpec("denmark_superliga", "Denmark", "Denmark Superliga", "Tier 1", "denmark", "superliga", (_yr_pat("superliga"), _yr_pat("superligaen")), "europe_winter", None, 2, 2014),
    CompetitionSpec("greece_super_league", "Greece", "Greece Super League", "Tier 1", "greece", "super_league", (_yr_pat("super league"),), "europe_winter", None, 2, 2014),
    CompetitionSpec("czech_chance_liga", "Czech Republic", "Czech Chance Liga", "Tier 1", "czech_republic", "chance_liga", (_yr_pat("chance liga"), _yr_pat("1\\. liga"), _yr_pat("fortuna liga")), "europe_winter", 16, 2, 2014),
    CompetitionSpec("poland_ekstraklasa", "Poland", "Poland Ekstraklasa", "Tier 1", "poland", "ekstraklasa", (_yr_pat("ekstraklasa"),), "europe_winter", None, 1, 2014),
    CompetitionSpec("norway_eliteserien", "Norway", "Norway Eliteserien", "Tier 1", "norway", "eliteserien", (_yr_pat("eliteserien"), _yr_pat("tippeligaen")), "calendar_year", 16, 1, 2014),
    CompetitionSpec("sweden_allsvenskan", "Sweden", "Sweden Allsvenskan", "Tier 1", "sweden", "allsvenskan", (_yr_pat("allsvenskan"),), "calendar_year", 16, 1, 2014),
    CompetitionSpec("j1_league", "Japan", "Japan J1 League", "Tier 1", "japan", "j1_league", (_yr_pat("j1 league"), _yr_pat("j1 100 year vision league")), "calendar_year", None, 1, 2014, True),
    CompetitionSpec("south_korea_k_league_1", "South Korea", "South Korea K League 1", "Tier 1", "south_korea", "k_league_1", (_yr_pat("k league 1"),), "calendar_year", 12, 2, 2014),
    CompetitionSpec("australia_a_league", "Australia", "Australia A-League", "Tier 1", "australia", "a_league", (_yr_pat("a-league"), _yr_pat("a league")), "europe_winter", None, 2, 2014),
    CompetitionSpec("brazil_serie_a", "Brazil", "Brazil Serie A", "Tier 1", "brazil", "serie_a", (_yr_pat("serie a"), _yr_pat("serie a betano")), "calendar_year", 20, 1, 2014),
    CompetitionSpec("argentina_liga_profesional", "Argentina", "Argentina Liga Profesional", "Tier 1", "argentina", "liga_profesional", (_yr_pat("liga profesional"), _yr_pat("torneo betano"), _yr_pat("superliga")), "calendar_year", None, 1, 2015),
    CompetitionSpec("mexico_liga_mx", "Mexico", "Mexico Liga MX", "Tier 1", "mexico", "liga_mx", (_yr_pat("liga mx"),), "europe_winter", 18, 2, 2014),

    # --- 15 TIER 2 HIGH-INTEGRITY SECONDARY LEAGUES ---
    CompetitionSpec("championship", "England", "English Championship", "Tier 2", "england", "championship", (_yr_pat("championship"),), "europe_winter", 24, 1, 2013),
    CompetitionSpec("serie_b", "Italy", "Italy Serie B", "Tier 2", "italy", "serie_b", (_yr_pat("serie b"),), "europe_winter", None, 1, 2013),
    CompetitionSpec("germany_2_bundesliga", "Germany", "Germany 2. Bundesliga", "Tier 2", "germany", "2_bundesliga", (_yr_pat("2\\. bundesliga"), _yr_pat("2 bundesliga")), "europe_winter", 18, 1, 2013),
    CompetitionSpec("france_ligue_2", "France", "France Ligue 2", "Tier 2", "france", "ligue_2", (_yr_pat("ligue 2"),), "europe_winter", None, 1, 2013),
    CompetitionSpec("spain_laliga2", "Spain", "Spain LaLiga2", "Tier 2", "spain", "laliga2", (_yr_pat("laliga2"), _yr_pat("laliga hypermotion"), _yr_pat("segunda division")), "europe_winter", 22, 1, 2013),
    CompetitionSpec("netherlands_eerste_divisie", "Netherlands", "Netherlands Eerste Divisie", "Tier 2", "netherlands", "eerste_divisie", (_yr_pat("eerste divisie"),), "europe_winter", 20, 1, 2014),
    CompetitionSpec("portugal_liga_portugal_2", "Portugal", "Portugal Liga Portugal 2", "Tier 2", "portugal", "liga_portugal_2", (_yr_pat("liga portugal 2"), _yr_pat("liga portugal 2 meu super"), _yr_pat("segunda liga")), "europe_winter", 18, 1, 2014),
    CompetitionSpec("belgium_challenger_pro_league", "Belgium", "Belgium Challenger Pro League", "Tier 2", "belgium", "challenger_pro_league", (_yr_pat("challenger pro league"), _yr_pat("first division b")), "europe_winter", None, 1, 2015),
    CompetitionSpec("scotland_championship", "Scotland", "Scotland Championship", "Tier 2", "scotland", "championship", (_yr_pat("championship"),), "europe_winter", 10, 2, 2014),
    CompetitionSpec("norway_obos_ligaen", "Norway", "Norway OBOS-ligaen", "Tier 2", "norway", "obos_ligaen", (_yr_pat("obos-ligaen"), _yr_pat("obos ligaen"), _yr_pat("1\\. divisjon")), "calendar_year", 16, 1, 2014),
    CompetitionSpec("sweden_superettan", "Sweden", "Sweden Superettan", "Tier 2", "sweden", "superettan", (_yr_pat("superettan"),), "calendar_year", 16, 1, 2014),
    CompetitionSpec("j2_league", "Japan", "Japan J2 League", "Tier 2", "japan", "j2_league", (_yr_pat("j2 league"),), "calendar_year", None, 1, 2015, True),
    CompetitionSpec("south_korea_k_league_2", "South Korea", "South Korea K League 2", "Tier 2", "south_korea", "k_league_2", (_yr_pat("k league 2"),), "calendar_year", None, 2, 2015),
    CompetitionSpec("brazil_serie_b", "Brazil", "Brazil Serie B", "Tier 2", "brazil", "serie_b", (_yr_pat("serie b"), _yr_pat("serie b superbet")), "calendar_year", 20, 1, 2014),
    CompetitionSpec("usa_usl_championship", "USA", "USA USL Championship", "Tier 2", "usa", "usl_championship", (_yr_pat("usl championship"),), "calendar_year", None, 2, 2016),

    # --- 15 CONTINENTAL / GLOBAL MARQUEES ---
    CompetitionSpec("champions_league", "Europe", "UEFA Champions League", "Continental", "europe", "champions_league", (_yr_pat("champions league"),), "continental", None, 2, 2010),
    CompetitionSpec("europa_league", "Europe", "UEFA Europa League", "Continental", "europe", "europa_league", (_yr_pat("europa league"), _yr_pat("uefa cup")), "continental", None, 2, 2010),
    CompetitionSpec("conference_league", "Europe", "UEFA Conference League", "Continental", "europe", "conference_league", (_yr_pat("conference league"), _yr_pat("europa conference league")), "continental", None, 2, 2021),
    CompetitionSpec("europe_euro", "Europe", "UEFA Euro", "Continental", "europe", "euro", (_yr_pat("euro"),), "continental", None, 2, 2008),
    CompetitionSpec("europe_uefa_nations_league", "Europe", "UEFA Nations League", "Continental", "europe", "uefa_nations_league", (_yr_pat("uefa nations league"),), "continental", None, 2, 2018),
    CompetitionSpec("south_america_copa_libertadores", "South America", "CONMEBOL Copa Libertadores", "Continental", "south_america", "copa_libertadores", (_yr_pat("copa libertadores"),), "continental", None, 2, 2012),
    CompetitionSpec("south_america_copa_sudamericana", "South America", "CONMEBOL Copa Sudamericana", "Continental", "south_america", "copa_sudamericana", (_yr_pat("copa sudamericana"),), "continental", None, 2, 2012),
    CompetitionSpec("south_america_recopa_sudamericana", "South America", "CONMEBOL Recopa Sudamericana", "Continental", "south_america", "recopa_sudamericana", (_yr_pat("recopa sudamericana"),), "continental", None, 2, 2012),
    CompetitionSpec("world_fifa_club_world_cup", "World", "FIFA Club World Cup", "Continental", "world", "fifa_club_world_cup", (_yr_pat("fifa club world cup"), _yr_pat("club world cup")), "continental", None, 2, 2012),
    CompetitionSpec("world_copa_euroamericana", "World", "Copa EuroAmericana", "Continental", "world", "copa_euroamericana", (_yr_pat("copa euroamericana"),), "continental", None, 2, 2013),
    CompetitionSpec("world_j_league_cup_copa_sudamericana", "World", "J.League Cup / Copa Sudamericana", "Continental", "world", "j_league_cup_copa_sudamericana", (_yr_pat("j\\.league cup / copa sudamericana"), _yr_pat("j league cup copa sudamericana")), "continental", None, 2, 2013),
    CompetitionSpec("world_kings_world_cup_clubs", "World", "Kings World Cup Clubs", "Continental", "world", "kings_world_cup_clubs", (_yr_pat("kings world cup clubs"),), "continental", None, 2, 2024),
    CompetitionSpec("world_kings_world_cup_nations", "World", "Kings World Cup Nations", "Continental", "world", "kings_world_cup_nations", (_yr_pat("kings world cup nations"),), "continental", None, 2, 2024),
    CompetitionSpec("world_match_world_cup", "World", "Match World Cup", "Continental", "world", "match_world_cup", (_yr_pat("match world cup"),), "continental", None, 2, 2013),
    CompetitionSpec("world_supercopa_euroamericana", "World", "Supercopa Euroamericana", "Continental", "world", "supercopa_euroamericana", (_yr_pat("supercopa euroamericana"),), "continental", None, 2, 2015),
]

SPECS_BY_KEY: Dict[str, CompetitionSpec] = {s.league_key: s for s in GREEN_54_LIST}

# Additional common aliases so tests & callers can look up by prefixed IDs (e.g. "europe_conference_league")
SPECS_BY_ID: Dict[str, CompetitionSpec] = dict(SPECS_BY_KEY)
for _s in GREEN_54_LIST:
    _pref = f"{_s.region_folder}_{_s.league_folder}"
    SPECS_BY_ID.setdefault(_pref, _s)


def resolve_competition(country: str, competition: str) -> Optional[CompetitionSpec]:
    """
    Resolves `(country, competition)` against the 54 Green Tier registry.
    Returns `None` immediately for any Non-Green, Youth, Women, Reserve, Cup, or MLS competition.
    """
    c_clean = re.sub(r"\s+", " ", str(country or "").strip()).lower()
    k_clean = re.sub(r"\s+", " ", str(competition or "").strip()).lower()
    if not c_clean or not k_clean:
        return None

    # Disqualify Non-Green categories immediately (note: allow "2. bundesliga" / "2 bundesliga")
    if NON_GREEN_DISQUALIFIERS.search(k_clean):
        return None

    for spec in GREEN_54_LIST:
        if spec.country.lower() != c_clean:
            continue
        for pat in spec.allowed_comp_regexes:
            if re.match(pat, k_clean, flags=re.IGNORECASE):
                return spec
    return None


def get_competition_spec(key_or_country: str, competition: Optional[str] = None) -> CompetitionSpec:
    """Fetches a verified Green Tier `CompetitionSpec` by key or `(country, competition)`, or raises ValueError."""
    if competition is None:
        k = str(key_or_country).strip().lower()
        if k in SPECS_BY_ID:
            return SPECS_BY_ID[k]
        raise ValueError(
            f"HARD BREAKPOINT — Competition key '{key_or_country}' is NOT in the 54 Green Tier Registry. "
            "Stop immediately and confirm with the Director before modeling."
        )
    spec = resolve_competition(key_or_country, competition)
    if spec is None:
        raise ValueError(
            f"HARD BREAKPOINT — '{key_or_country} / {competition}' is NON-GREEN (Cup, Youth, Women, Lower-Tier, or Excluded MLS). "
            "Stop immediately and request explicit Director confirmation."
        )
    return spec
