"""Optimizer yang benar-benar mengonsumsi event dari DB (bukan data sintetis).

Dua model OR-Tools:
1. Scheduling: pilih pemain yang istirahat tiap blok 15 menit untuk memaksimalkan
   pemulihan (bobot = kelelahan dari event idle/movement).
2. VRP: rute kru kamera antar zona lapangan (koordinat dari event occupancy).

Keduanya dibandingkan dengan greedy. Ada juga uji sensitivitas dengan event
yang sengaja dirusak.

Keluaran: eval/optimizer_from_events.csv, eval/optimizer_sensitivity.csv
"""

from __future__ import annotations

import csv
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from ortools.sat.python import cp_model

from src.config import PROJECT_ROOT
from src.db.models import make_session_factory

N_BLOCKS = 6
BLOCK_MINUTES = 15
MAX_ON_FIELD = 10
MAX_REST_PER_PLAYER = 4
SQUAD_SIZE = 22


def load_events(session_id: int) -> list[dict]:
    factory = make_session_factory()
    with factory() as db:
        from src.db.models import Event

        rows = db.query(Event).filter_by(session_id=session_id).all()
        return [
            {
                "event_type": r.event_type,
                "frame_start": r.frame_start,
                "frame_end": r.frame_end,
                "track_ids": r.track_ids or [],
                "payload": r.payload or {},
            }
            for r in rows
        ]


def player_fatigue(events: list[dict]) -> dict[int, int]:
    """Kelelahan per pemain = durasi idle + movement (frame), diskalakan 0-100."""
    frames = defaultdict(int)
    for e in events:
        if e["event_type"] not in ("idle", "movement"):
            continue
        frames_n = max(1, e["frame_end"] - e["frame_start"])
        for tid in e["track_ids"]:
            frames[int(tid)] += frames_n
    eligible = {tid: n for tid, n in frames.items() if n >= 20}
    if not eligible:
        return {}
    mx = max(eligible.values())
    return {tid: max(1, round(n / mx * 100)) for tid, n in eligible.items()}


def _squad(fatigue: dict[int, int]) -> list[int]:
    return sorted(fatigue, key=lambda p: -fatigue[p])[:SQUAD_SIZE]


def schedule_ortools(fatigue: dict[int, int]):
    players = _squad(fatigue)
    n = len(players)
    if n <= MAX_ON_FIELD:
        return None
    min_rest = n - MAX_ON_FIELD
    model = cp_model.CpModel()
    rest = {(i, b): model.NewBoolVar(f"rest_{i}_{b}") for i in range(n) for b in range(N_BLOCKS)}
    for b in range(N_BLOCKS):
        model.Add(sum(rest[(i, b)] for i in range(n)) >= min_rest)
    for i in range(n):
        model.Add(sum(rest[(i, b)] for b in range(N_BLOCKS)) <= MAX_REST_PER_PLAYER)
    model.Maximize(sum(fatigue[players[i]] * rest[(i, b)] for i in range(n) for b in range(N_BLOCKS)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return int(solver.ObjectiveValue())


def schedule_greedy(fatigue: dict[int, int]):
    players = _squad(fatigue)
    n = len(players)
    if n <= MAX_ON_FIELD:
        return None
    min_rest = n - MAX_ON_FIELD
    used = defaultdict(int)
    total = 0
    for b in range(N_BLOCKS):
        candidates = [p for p in players if used[p] < MAX_REST_PER_PLAYER]
        chosen = candidates[:min_rest]
        for p in chosen:
            total += fatigue[p]
            used[p] += 1
    return total


def zone_venues(events: list[dict], grid=(3, 3)):
    counts = defaultdict(int)
    coords = {}
    for e in events:
        if e["event_type"] != "zone_occupancy":
            continue
        z = e["payload"].get("zone")
        if not z:
            continue
        zx, zy = int(z[0]), int(z[1])
        counts[(zx, zy)] += e["payload"].get("frames", 1)
        coords[(zx, zy)] = ((zx + 0.5) / grid[0], (zy + 0.5) / grid[1])
    top = sorted(counts, key=lambda k: -counts[k])[:8]
    return top, coords


def distance_matrix(zones, coords):
    n = len(zones)
    m = [[0] * n for _ in range(n)]
    for i, a in enumerate(zones):
        for j, b in enumerate(zones):
            if i == j:
                continue
            dx = coords[a][0] - coords[b][0]
            dy = coords[a][1] - coords[b][1]
            m[i][j] = max(1, round(math.hypot(dx, dy) * 1000))
    return m


def vrp_ortools(dist, num_vehicles=2, capacity=4):
    n = len(dist)
    if n < 2:
        return None
    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def cb(i, j):
        return int(dist[manager.IndexToNode(i)][manager.IndexToNode(j)])

    idx = routing.RegisterTransitCallback(cb)
    routing.SetArcCostEvaluatorOfAllVehicles(idx)
    demand_cb = routing.RegisterUnaryTransitCallback(lambda i: 0 if manager.IndexToNode(i) == 0 else 1)
    routing.AddDimensionWithVehicleCapacity(demand_cb, 0, [capacity] * num_vehicles, True, "Capacity")
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.time_limit.seconds = 5
    sol = routing.SolveWithParameters(params)
    if sol is None:
        return None
    return int(sol.ObjectiveValue())


def vrp_greedy(dist, num_vehicles=2, capacity=4):
    n = len(dist)
    if n < 2:
        return None
    unvisited = set(range(1, n))
    total = 0
    for _ in range(num_vehicles):
        cur = 0
        served = 0
        while unvisited and served < capacity:
            nxt = min(unvisited, key=lambda j: dist[cur][j])
            total += dist[cur][nxt]
            unvisited.remove(nxt)
            cur = nxt
            served += 1
        total += dist[cur][0]
    return total


def degraded(events, seed=7):
    rng = random.Random(seed)
    out = []
    for e in events:
        if rng.random() < 0.30:
            continue
        e = dict(e)
        e["track_ids"] = [rng.randint(1, 999) for _ in e["track_ids"]]
        out.append(e)
    return out


def main():
    events = load_events(7)  # session dengan event possession terbaru
    fatigue = player_fatigue(events)
    zones, coords = zone_venues(events)
    dist = distance_matrix(zones, coords)

    t0 = time.perf_counter()
    s_ort = schedule_ortools(fatigue)
    t_sched = time.perf_counter() - t0
    s_greedy = schedule_greedy(fatigue)
    t0 = time.perf_counter()
    v_ort = vrp_ortools(dist)
    t_vrp = time.perf_counter() - t0
    v_greedy = vrp_greedy(dist)

    rows = [
        {
            "model": "scheduling (maximize fatigue relief)",
            "greedy": s_greedy, "ortools": s_ort,
            "gap_pct": round(100 * (s_ort - s_greedy) / max(1, abs(s_greedy)), 2),
            "time_ortools_s": round(t_sched, 4),
            "n_players": len(fatigue), "n_zones": len(zones),
        },
        {
            "model": "VRP (minimize distance)",
            "greedy": v_greedy, "ortools": v_ort,
            "gap_pct": round(100 * (v_greedy - v_ort) / max(1, v_greedy), 2),
            "time_ortools_s": round(t_vrp, 4),
            "n_players": len(fatigue), "n_zones": len(zones),
        },
    ]
    out = PROJECT_ROOT / "eval" / "optimizer_from_events.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Sensitivitas: event tracker dirusak -> objektif berubah
    deg = degraded(events)
    df = player_fatigue(deg)
    dz, dc = zone_venues(deg)
    dd = distance_matrix(dz, dc)
    sens = [
        {"kondisi": "baseline", "scheduling_obj": s_ort, "vrp_obj": v_ort,
         "n_player": len(fatigue), "n_zona": len(zones)},
        {"kondisi": "degraded (drop 30% + ID acak)", "scheduling_obj": schedule_ortools(df),
         "vrp_obj": vrp_ortools(dd), "n_player": len(df), "n_zona": len(dz)},
    ]
    out2 = PROJECT_ROOT / "eval" / "optimizer_sensitivity.csv"
    with out2.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens[0].keys()))
        w.writeheader(); w.writerows(sens)

    print(rows)
    print(sens)


if __name__ == "__main__":
    main()
