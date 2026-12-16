"""
Cricsheet ball-by-ball JSON match parser for PitchCast (Objective 1).

Extracts empirical innings-level proxy targets from real Cricsheet v1.0.0 JSON files:
- Swing Proxy Index (0-100): derived from early-over (overs 1-10) dot-ball rate,
  wicket rate, and bowled/LBW/caught-behind dismissal proportion.
- Bounce Proxy Index (0-100): derived from overall scoring velocity, caught
  dismissal proportion (especially behind/slip), and boundary-to-dot ratio.

Drop any downloaded Cricsheet JSON match bundle into data/raw/cricsheet_real/
and run build_dataset.py to ingest them automatically alongside the baseline dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def parse_cricsheet_match(json_path: Path) -> List[Dict]:
    """Parse one Cricsheet v1.0.0 JSON file into innings-level empirical records."""
    with open(json_path, "r", encoding="utf-8") as f:
        match = json.load(f)

    info = match.get("info", {})
    match_date = (info.get("dates") or ["unknown"])[0]
    match_type = info.get("match_type", "Unknown")
    venue_name = info.get("venue", "Unknown")
    city = info.get("city", "Unknown")

    records: List[Dict] = []

    for inn_idx, inning in enumerate(match.get("innings", []), start=1):
        batting_team = inning.get("team", "Unknown")
        total_balls = 0
        total_runs = 0
        dot_balls = 0
        boundaries = 0
        wickets_total = 0
        caught_wickets = 0
        bowled_lbw_wickets = 0

        early_balls = 0
        early_dots = 0
        early_wickets = 0
        early_swing_dismissals = 0  # bowled, lbw, caught

        overs_list = inning.get("overs", [])
        for over_obj in overs_list:
            over_num = int(over_obj.get("over", 0))
            for delivery in over_obj.get("deliveries", []):
                runs_info = delivery.get("runs", {})
                batter_runs = int(runs_info.get("batter", 0))
                total_r = int(runs_info.get("total", 0))

                total_balls += 1
                total_runs += total_r
                if total_r == 0:
                    dot_balls += 1
                if batter_runs in (4, 6):
                    boundaries += 1

                is_early = over_num < 10
                if is_early:
                    early_balls += 1
                    if total_r == 0:
                        early_dots += 1

                for wicket in delivery.get("wickets", []):
                    kind = (wicket.get("kind") or "").lower()
                    wickets_total += 1
                    if kind == "caught":
                        caught_wickets += 1
                    if kind in ("bowled", "lbw"):
                        bowled_lbw_wickets += 1
                    if is_early:
                        early_wickets += 1
                        if kind in ("bowled", "lbw", "caught"):
                            early_swing_dismissals += 1

        if total_balls == 0:
            continue

        early_dot_rate = early_dots / early_balls if early_balls else 0.0
        early_wkt_rate = early_wickets / early_balls if early_balls else 0.0
        swing_dismissal_share = (
            early_swing_dismissals / early_wickets if early_wickets else 0.0
        )
        run_rate = (total_runs / total_balls) * 6.0
        dot_rate = dot_balls / total_balls
        boundary_rate = boundaries / total_balls
        caught_share = caught_wickets / wickets_total if wickets_total else 0.0

        # Empirical proxy indices scaled to [0, 100]
        empirical_swing_index = min(
            100.0,
            max(
                5.0,
                100.0
                * (
                    0.40 * early_dot_rate
                    + 0.35 * min(1.0, early_wkt_rate * 8.0)
                    + 0.25 * swing_dismissal_share
                ),
            ),
        )
        empirical_bounce_index = min(
            100.0,
            max(
                5.0,
                100.0
                * (
                    0.40 * caught_share
                    + 0.35 * min(1.0, boundary_rate * 4.0)
                    + 0.25 * min(1.0, run_rate / 7.5)
                ),
            ),
        )

        records.append(
            {
                "source_file": json_path.name,
                "match_date": match_date,
                "match_type": match_type,
                "venue_name": venue_name,
                "city": city,
                "innings": inn_idx,
                "batting_team": batting_team,
                "overs_bowled": round(total_balls / 6.0, 1),
                "total_runs": total_runs,
                "wickets": wickets_total,
                "dot_rate": round(dot_rate, 4),
                "early_dot_rate": round(early_dot_rate, 4),
                "early_wicket_rate": round(early_wkt_rate, 4),
                "bowled_lbw_wickets": bowled_lbw_wickets,
                "caught_wickets": caught_wickets,
                "empirical_swing_index": round(empirical_swing_index, 2),
                "empirical_bounce_index": round(empirical_bounce_index, 2),
            }
        )

    return records


def parse_directory(directory: Path) -> List[Dict]:
    """Parse all JSON files in a Cricsheet directory."""
    if not directory.exists():
        return []
    all_records: List[Dict] = []
    for json_file in sorted(directory.glob("*.json")):
        all_records.extend(parse_cricsheet_match(json_file))
    return all_records
