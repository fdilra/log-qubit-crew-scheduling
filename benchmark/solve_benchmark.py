#!/usr/bin/env python3
"""
Exact classical benchmark solver for the Accenture Crew Scheduling Challenge.

Formulation:
  Exact Integer Multi-Commodity Flow (MCF) on a contracted space-time DAG,
  with one commodity per candidate home station s in S.

  - Guarantees global optimality when HiGHS terminates with 0% MIP gap.
  - Also computes trivial (sweep-line), single-commodity circulation, and
    MCF LP relaxation lower bounds for benchmarking.
  - Optionally finds a minimum-deadhead schedule among all globally optimal
    solutions (fixing sum_s N_s == N*).
  - Reconstructs valid person schedules via exact DAG flow decomposition and
    verifies every output CSV with the repository's ``judge.py``.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import highspy


INF = highspy.kHighsInf


@dataclass(frozen=True)
class Route:
    route_id: int
    dep_station: int
    dep_time: int
    arr_station: int
    arr_time: int


def load_instance(path: Path) -> List[Route]:
    routes: List[Route] = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = Route(
                route_id=int(row["route_id"]),
                dep_station=int(row["dep_station"]),
                dep_time=int(row["dep_time"]),
                arr_station=int(row["arr_station"]),
                arr_time=int(row["arr_time"]),
            )
            if not (0 <= r.dep_time < r.arr_time <= 1440):
                raise ValueError(f"Invalid route times: {r}")
            routes.append(r)
    return routes


def max_concurrent_routes_lb(routes: List[Route]) -> int:
    """Trivial sweep-line lower bound: max routes active at the same instant."""
    events: List[Tuple[int, int]] = []
    for r in routes:
        events.append((r.dep_time, 1))
        events.append((r.arr_time, -1))
    # Arrivals (-1) before departures (+1) at equal timestamps (0-wait transfer allowed)
    events.sort(key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, delta in events:
        cur += delta
        if cur > best:
            best = cur
    return best


def solve_single_commodity_lb(routes: List[Route]) -> int:
    """Single-commodity min-cost circulation lower bound (relaxes home-station identity)."""
    times: Dict[int, set[int]] = defaultdict(set)
    for r in routes:
        times[r.dep_station].add(r.dep_time)
        times[r.arr_station].add(r.arr_time)

    stations = sorted(times)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)

    # Track incident arcs per node: (col_idx, coeff)
    node_inc: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)

    def add_arc(u: Tuple[int, int], v: Tuple[int, int], lb: float, cost: float) -> int:
        col = h.getNumCol()
        h.addCol(cost, lb, INF, 0, [], [])
        node_inc[u].append((col, 1.0))
        node_inc[v].append((col, -1.0))
        return col

    for s in stations:
        ts = sorted(times[s])
        for t1, t2 in zip(ts, ts[1:]):
            add_arc((s, t1), (s, t2), lb=0.0, cost=0.0)
        # Overnight wrap-around arc
        add_arc((s, ts[-1]), (s, ts[0]), lb=0.0, cost=1.0)

    for r in routes:
        add_arc((r.dep_station, r.dep_time), (r.arr_station, r.arr_time), lb=1.0, cost=0.0)

    for node, entries in node_inc.items():
        idxs = [c for c, _ in entries]
        vals = [v for _, v in entries]
        h.addRow(0.0, 0.0, len(idxs), idxs, vals)

    h.run()
    status = h.getModelStatus()
    if status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"Single-commodity LP failed with status {status}")
    return int(round(h.getObjectiveValue()))


@dataclass
class CommoditySubgraph:
    station: int
    src: Tuple[int, int]
    snk: Tuple[int, int]
    nodes: List[Tuple[int, int]]
    route_arcs: List[Route]
    wait_arcs: List[Tuple[Tuple[int, int], Tuple[int, int]]]


def build_pruned_commodities(routes: List[Route]) -> Tuple[List[CommoditySubgraph], Dict[int, List[int]]]:
    """Build exact reachability-pruned, waiting-contracted space-time subgraphs per home station."""
    times: Dict[int, set[int]] = defaultdict(set)
    for r in routes:
        times[r.dep_station].add(r.dep_time)
        times[r.arr_station].add(r.arr_time)

    stations = sorted(times)
    adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], Optional[Route]]]] = defaultdict(list)
    radj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], Optional[Route]]]] = defaultdict(list)

    for s in stations:
        ts = sorted(times[s])
        for t1, t2 in zip(ts, ts[1:]):
            u, v = (s, t1), (s, t2)
            adj[u].append((v, None))
            radj[v].append((u, None))

    for r in routes:
        u = (r.dep_station, r.dep_time)
        v = (r.arr_station, r.arr_time)
        adj[u].append((v, r))
        radj[v].append((u, r))

    commodities: List[CommoditySubgraph] = []
    route_to_stations: Dict[int, List[int]] = {r.route_id: [] for r in routes}

    for s in stations:
        dep_ts = [r.dep_time for r in routes if r.dep_station == s]
        arr_ts = [r.arr_time for r in routes if r.arr_station == s]
        if not dep_ts or not arr_ts or min(dep_ts) >= max(arr_ts):
            continue

        src = (s, min(dep_ts))
        snk = (s, max(arr_ts))

        fwd = {src}
        q = deque([src])
        while q:
            u = q.popleft()
            for v, _ in adj[u]:
                if v not in fwd:
                    fwd.add(v)
                    q.append(v)

        bwd = {snk}
        q = deque([snk])
        while q:
            u = q.popleft()
            for v, _ in radj[u]:
                if v not in bwd:
                    bwd.add(v)
                    q.append(v)

        active = fwd & bwd
        active_routes: List[Route] = []
        used_nodes = {src, snk}
        for r in routes:
            u = (r.dep_station, r.dep_time)
            v = (r.arr_station, r.arr_time)
            if u in active and v in active:
                active_routes.append(r)
                used_nodes.add(u)
                used_nodes.add(v)
                route_to_stations[r.route_id].append(s)

        if not active_routes:
            continue

        by_station: Dict[int, List[int]] = defaultdict(list)
        for st, t in used_nodes:
            by_station[st].append(t)
        wait_arcs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for st, ts in sorted(by_station.items()):
            ts.sort()
            for t1, t2 in zip(ts, ts[1:]):
                wait_arcs.append(((st, t1), (st, t2)))

        commodities.append(
            CommoditySubgraph(
                station=s,
                src=src,
                snk=snk,
                nodes=sorted(used_nodes),
                route_arcs=active_routes,
                wait_arcs=wait_arcs,
            )
        )

    for rid, ss in route_to_stations.items():
        if not ss:
            raise ValueError(f"Instance is infeasible: route {rid} cannot be covered by any home station.")

    return commodities, route_to_stations


def decompose_commodity_flow(
    cg: CommoditySubgraph,
    n_people: int,
    route_flows: Dict[int, int],
    wait_flows: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int],
) -> List[List[int]]:
    """Decompose an integer DAG flow of value n_people from src to snk into n_people route lists."""
    # Build outgoing adjacency: node -> list of [dest, rid_or_None, remaining_flow]
    outgoing: Dict[Tuple[int, int], List[List[object]]] = defaultdict(list)
    for r in cg.route_arcs:
        fl = route_flows.get(r.route_id, 0)
        if fl > 0:
            u = (r.dep_station, r.dep_time)
            v = (r.arr_station, r.arr_time)
            outgoing[u].append([v, r.route_id, fl])
    for u, v in cg.wait_arcs:
        fl = wait_flows.get((u, v), 0)
        if fl > 0:
            outgoing[u].append([v, None, fl])

    schedules: List[List[int]] = []
    for _ in range(n_people):
        cur = cg.src
        path_routes: List[int] = []
        while cur != cg.snk:
            edges = outgoing[cur]
            chosen = None
            for e in edges:
                if e[2] > 0:
                    chosen = e
                    break
            if chosen is None:
                raise RuntimeError(f"Flow decomposition stuck at node {cur} for home station {cg.station}")
            chosen[2] -= 1
            if chosen[1] is not None:
                path_routes.append(chosen[1])
            cur = chosen[0]
        if not path_routes:
            raise RuntimeError(f"Extracted empty wait-only path for station {cg.station} (suboptimal flow!)")
        schedules.append(path_routes)

    # Verify all flow was consumed
    for u, edges in outgoing.items():
        for v, rid, rem in edges:
            if rem != 0:
                raise RuntimeError(f"Leftover flow {rem} on arc {u}->{v} (route={rid}) for station {cg.station}")

    return schedules


def solve_instance(instance_path: Path, solution_path: Path, minimize_deadhead: bool = True) -> dict:
    routes = load_instance(instance_path)
    stations = sorted({r.dep_station for r in routes} | {r.arr_station for r in routes})

    t0 = time.perf_counter()
    triv_lb = max_concurrent_routes_lb(routes)
    sc_lb = solve_single_commodity_lb(routes)
    commodities, route_to_stations = build_pruned_commodities(routes)
    build_time = time.perf_counter() - t0

    forced_routes = sum(1 for ss in route_to_stations.values() if len(ss) == 1)

    # Build HiGHS model
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 0.0)

    n_col: Dict[int, int] = {}
    route_col: Dict[Tuple[int, int], int] = {}
    wait_col: Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int] = {}

    # 1. Variables
    for cg in commodities:
        s = cg.station
        col = h.getNumCol()
        h.addCol(1.0, 0.0, INF, 0, [], [])
        n_col[s] = col

        for r in cg.route_arcs:
            col = h.getNumCol()
            h.addCol(0.0, 0.0, INF, 0, [], [])
            route_col[(s, r.route_id)] = col

        for u, v in cg.wait_arcs:
            col = h.getNumCol()
            h.addCol(0.0, 0.0, INF, 0, [], [])
            wait_col[(s, u, v)] = col

    num_vars = h.getNumCol()
    num_route_vars = len(route_col)
    num_wait_vars = len(wait_col)

    # 2. Flow conservation constraints per commodity
    num_flow_rows = 0
    for cg in commodities:
        s = cg.station
        inc: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        inc[cg.src].append((n_col[s], -1.0))
        inc[cg.snk].append((n_col[s], 1.0))
        for r in cg.route_arcs:
            c = route_col[(s, r.route_id)]
            inc[(r.dep_station, r.dep_time)].append((c, 1.0))
            inc[(r.arr_station, r.arr_time)].append((c, -1.0))
        for u, v in cg.wait_arcs:
            c = wait_col[(s, u, v)]
            inc[u].append((c, 1.0))
            inc[v].append((c, -1.0))
        for node in cg.nodes:
            entries = inc[node]
            idxs = [c for c, _ in entries]
            vals = [v for _, v in entries]
            h.addRow(0.0, 0.0, len(idxs), idxs, vals)
            num_flow_rows += 1

    # 3. Route coverage constraints: sum_s f^(s)_r >= 1
    for r in routes:
        idxs = [route_col[(s, r.route_id)] for s in route_to_stations[r.route_id]]
        vals = [1.0] * len(idxs)
        h.addRow(1.0, INF, len(idxs), idxs, vals)

    # Solve LP relaxation first
    t_lp = time.perf_counter()
    h.run()
    lp_time = time.perf_counter() - t_lp
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"LP relaxation failed: {h.getModelStatus()}")
    lp_opt = float(h.getObjectiveValue())
    lp_ceil = math.ceil(lp_opt - 1e-9)

    # Now switch all variables to integer and solve MILP to 0% gap
    h.changeColsIntegrality(
        num_vars,
        list(range(num_vars)),
        [highspy.HighsVarType.kInteger] * num_vars,
    )

    t_mip = time.perf_counter()
    h.run()
    mip_time = time.perf_counter() - t_mip
    mip_status = h.getModelStatus()
    if mip_status != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"MILP failed to reach proven optimality: {mip_status}")

    info = h.getInfo()
    n_opt = int(round(h.getObjectiveValue()))
    mip_dual_bound = float(info.mip_dual_bound)
    mip_gap = float(info.mip_gap)
    mip_nodes = int(info.mip_node_count)

    # Secondary pass: fix total people == n_opt and minimize deadheading (total route legs)
    deadhead_opt_time = 0.0
    if minimize_deadhead:
        n_cols_list = [n_col[cg.station] for cg in commodities]
        h.addRow(float(n_opt), float(n_opt), len(n_cols_list), n_cols_list, [1.0] * len(n_cols_list))
        new_costs = [0.0] * num_vars
        for col in route_col.values():
            new_costs[col] = 1.0
        h.changeColsCost(num_vars, list(range(num_vars)), new_costs)
        t_dh = time.perf_counter()
        h.run()
        deadhead_opt_time = time.perf_counter() - t_dh
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"Secondary deadhead minimization failed: {h.getModelStatus()}")

    col_vals = h.getSolution().col_value

    def iv(col: int) -> int:
        val = col_vals[col]
        rval = int(round(val))
        if abs(val - rval) > 1e-5:
            raise RuntimeError(f"Non-integer variable value {val} at col {col}")
        return rval

    # Extract schedules via DAG path decomposition
    all_schedules: List[Tuple[int, List[int]]] = []
    people_by_station: Dict[int, int] = {}
    total_legs = 0
    for cg in commodities:
        s = cg.station
        ns = iv(n_col[s])
        if ns > 0:
            people_by_station[s] = ns
            r_flows = {r.route_id: iv(route_col[(s, r.route_id)]) for r in cg.route_arcs}
            w_flows = {(u, v): iv(wait_col[(s, u, v)]) for u, v in cg.wait_arcs}
            scheds = decompose_commodity_flow(cg, ns, r_flows, w_flows)
            for sc in scheds:
                all_schedules.append((s, sc))
                total_legs += len(sc)

    assert len(all_schedules) == n_opt, f"Expected {n_opt} schedules, got {len(all_schedules)}"
    deadhead_legs = total_legs - len(routes)

    # Write output CSV
    with solution_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["person_id", "route_id"])
        for pid, (_, sched) in enumerate(all_schedules, start=1):
            for rid in sched:
                writer.writerow([pid, rid])

    # Validate using canonical judge.py at repository root
    judge_script = Path(__file__).resolve().parent.parent / "judge.py"
    proc = subprocess.run(
        [sys.executable, str(judge_script), str(instance_path), str(solution_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Judge rejected {solution_path}:\n{proc.stdout}\n{proc.stderr}")
    judge_res = json.loads(proc.stdout)
    assert judge_res["valid"] is True and judge_res["people"] == n_opt

    route_lengths = [len(sc) for _, sc in all_schedules]

    return {
        "instance": instance_path.name,
        "solution": solution_path.name,
        "routes": len(routes),
        "stations": len(stations),
        "active_commodities": len(commodities),
        "forced_routes": forced_routes,
        "mcf_vars": num_vars,
        "mcf_route_vars": num_route_vars,
        "mcf_wait_vars": num_wait_vars,
        "mcf_flow_rows": num_flow_rows,
        "trivial_lb": triv_lb,
        "single_commodity_lb": sc_lb,
        "lp_opt": lp_opt,
        "lp_ceil_lb": lp_ceil,
        "optimal_N": n_opt,
        "mip_dual_bound": mip_dual_bound,
        "mip_gap": mip_gap,
        "mip_nodes": mip_nodes,
        "build_time_s": build_time,
        "lp_time_s": lp_time,
        "mip_time_s": mip_time,
        "deadhead_opt_time_s": deadhead_opt_time,
        "total_legs": total_legs,
        "deadhead_legs": deadhead_legs,
        "min_routes_per_person": min(route_lengths),
        "max_routes_per_person": max(route_lengths),
        "people_by_station": people_by_station,
        "judge_valid": judge_res["valid"],
    }


def main() -> None:
    base = Path(__file__).resolve().parent
    instances_dir = base.parent / "instances"
    instances = [
        ("small", "instance_small.csv", "solution_small.csv"),
        ("mediumA", "instance_mediumA.csv", "solution_mediumA.csv"),
        ("mediumB", "instance_mediumB.csv", "solution_mediumB.csv"),
        ("large", "instance_large.csv", "solution_large.csv"),
    ]

    results = []
    for name, inst_file, sol_file in instances:
        res = solve_instance(instances_dir / inst_file, base / sol_file, minimize_deadhead=True)
        res["name"] = name
        results.append(res)
        print(
            f"[{name:7s}] VALID | N* = {res['optimal_N']:2d} "
            f"(LB: sweep={res['trivial_lb']}, 1-comm={res['single_commodity_lb']}, LP={res['lp_opt']:.4f}) | "
            f"gap={res['mip_gap']:.2e} | nodes={res['mip_nodes']} | "
            f"mip={res['mip_time_s']*1000:.1f}ms | deadheads={res['deadhead_legs']}"
        )

    out_json = base / "benchmark_results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed metrics to {out_json}")


if __name__ == "__main__":
    main()
