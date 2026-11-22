"""OR-Tools: penjadwalan rotasi menit bermain, dibandingkan dengan greedy.

Masalah: dari N pemain dengan target menit, tentukan di blok 15 menit mana
seorang pemain istirahat, dengan batasan:
- pada setiap blok, jumlah pemain di lapangan <= kapasitas (max_on_field)
- total istirahat tiap pemain = 90 - target menitnya

Baseline greedy: pada tiap blok, istirahatkan pemain dengan kebutuhan istirahat
tersisa terbesar.
"""

from __future__ import annotations

from ortools.sat.python import cp_model


def build_schedule(players, total_minutes=90, block=15, max_on_field=11):
    """players: list of dict {'name': str, 'target': int}.

    Mengembalikan dict {nama: list blok (0/1, 1=istirahat)} dan ringkasan.
    """
    n_blocks = total_minutes // block
    n_players = len(players)
    rest_needed = [total_minutes - p["target"] for p in players]
    rest_blocks_needed = [r // block for r in rest_needed]
    min_rest_per_block = n_players - max_on_field

    model = cp_model.CpModel()
    rest = {}
    for i in range(n_players):
        for b in range(n_blocks):
            rest[(i, b)] = model.NewBoolVar(f"rest_{i}_{b}")

    # Total istirahat per pemain (dalam blok).
    for i in range(n_players):
        model.Add(sum(rest[(i, b)] for b in range(n_blocks)) == rest_blocks_needed[i])

    # Minimal istirahat per blok.
    for b in range(n_blocks):
        model.Add(sum(rest[(i, b)] for i in range(n_players)) >= min_rest_per_block)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("CP-SAT tidak menemukan solusi penjadwalan")

    schedule = {}
    for i, player in enumerate(players):
        schedule[player["name"]] = [int(solver.Value(rest[(i, b)])) for b in range(n_blocks)]

    return {
        "blocks": n_blocks,
        "block_minutes": block,
        "schedule": schedule,
        "status": solver.StatusName(status),
    }


def greedy_schedule(players, total_minutes=90, block=15, max_on_field=11):
    n_blocks = total_minutes // block
    n_players = len(players)
    rest_needed = {p["name"]: (total_minutes - p["target"]) // block for p in players}
    schedule = {p["name"]: [0] * n_blocks for p in players}

    for b in range(n_blocks):
        # istirahatkan pemain dengan kebutuhan tersisa terbesar
        ranking = sorted(players, key=lambda p: rest_needed[p["name"]], reverse=True)
        to_rest = n_players - max_on_field
        for player in ranking[:to_rest]:
            schedule[player["name"]][b] = 1
            rest_needed[player["name"]] = max(0, rest_needed[player["name"]] - 1)

    return {"blocks": n_blocks, "block_minutes": block, "schedule": schedule}


def evaluate(schedule, players, total_minutes=90, block=15):
    """Hitung deviasi total menit aktual vs target."""
    n_blocks = total_minutes // block
    deviation = {}
    for player in players:
        rested = sum(schedule["schedule"][player["name"]]) * block
        actual = total_minutes - rested
        deviation[player["name"]] = actual - player["target"]
    return {
        "deviation": deviation,
        "max_abs_deviation": max(abs(v) for v in deviation.values()),
        "total_abs_deviation": sum(abs(v) for v in deviation.values()),
    }
