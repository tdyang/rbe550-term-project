"""Batch experiments behind the final report's results tables. Every run is
headless and deterministic per seed; each experiment writes its raw rows
to results/<name>.json and prints a summary plus LaTeX table rows.

  planners  Live planners (dwa, dstar, hybrid) and the oracle (offline
            planner with full knowledge) on the same roaming courses.
  routes    The dwa planner with its global route from D* Lite, or from
            A* or Dijkstra rerun from scratch every contact.
  redirect  Objective 4 ablation: the full planner vs. a no-redirect
            baseline (ball rigidly beside the chassis) on the same raw
            courses, with why each failure happened.
  density   Objective 5: completion (with 95% intervals), dribble cycles
            survived, collisions, path overhead, and redirect frequency vs.
            obstacle count, from an obstacle-free baseline (0 obstacles)
            up; also writes figures/density.png. --terrain runs it on a
            sloped floor, --counts picks the obstacle counts, --lookahead K
            adds the live planner with K-bounce lookahead as another line.
  density-plot  Reprint the density table and redraw its figure from
            the saved results without rerunning (same --terrain/--lookahead).
  lookahead Stretch goal 2: the live planner at each lookahead depth on
            the same courses -- outcomes, how often no arm angle was fully
            clear, replan cost vs. the dribble cycle, and courses gained or
            lost against depth 1. Needs live_planning.LOOKAHEAD_BOUNCES.
  robustness  The live planner with roaming obstacles' random turns off
            and on (which its prediction can't foresee), for both
            predictors: how much it degrades when its motion model is wrong.
  slopes    Sloped floors (terrain.py): the live planner on each terrain
            with the slope-aware push and with the original flat-floor
            mirror law, on the same courses, plus flat ground as baseline.

Run:
    python experiments.py planners [--seeds 30]
    python experiments.py redirect [--courses 60]
    python experiments.py density  [--seeds 20]
    python experiments.py density-plot
    python experiments.py density --terrain incline:6 --counts 0,4,8
    python experiments.py lookahead [--seeds 60] [--depths 1,2,3]
    python experiments.py density --lookahead 2
    python experiments.py robustness [--seeds 60]
    python experiments.py slopes [--seeds 30] [--terrains flat,decline:3,incline:3]
"""

import argparse
import contextlib
import io
import json
import math
import os
import random
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
WORKERS = max(1, (os.cpu_count() or 2) - 1)


def _run_quiet(job):
    """One headless simulation run in a worker process. `overrides` patches
    course-generation parameters on the obstacles module (the course cache
    keys on them, so overridden courses never collide with default ones)."""
    seed, planner, motion, overrides, *rest = job
    run_kwargs = rest[0] if rest else {}
    import importlib
    import obstacles
    import simulation
    for name, value in overrides.items():
        module, _, attr = name.rpartition(".")   # "live_planning.PREDICTION", or a bare obstacles attribute
        target = importlib.import_module(module) if module else obstacles
        if not hasattr(target, attr):   # a typo or unimplemented knob would otherwise change nothing, silently
            raise AttributeError(f"override {name!r}: {target.__name__} has no attribute {attr!r}")
        setattr(target, attr, value)
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            result = simulation.run(seed, planner, motion, headless=True, verbose=False, **run_kwargs)
        except RuntimeError as e:   # no acceptable course for this seed
            result = {"seed": seed, "planner": planner, "complete": False, "error": str(e)}
    result["overrides"] = {k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()}
    return result


def _plan_quiet(job):
    """Objective 4 ablation on one raw course: plan it with and without
    redirection, recording success, failure stage, and path length."""
    seed, = job
    from obstacles import generate_course
    from planning import plan_course
    obstacles = generate_course(random.Random(seed), "oscillate")
    row = {"seed": seed, "obstacles": len(obstacles), "moving": sum(o.moving for o in obstacles)}
    for label, redirect in (("full", True), ("no_redirect", False)):
        path, _phis, reason = plan_course(obstacles, redirect=redirect)
        row[label] = reason
        row[f"{label}_len"] = (sum(math.dist(a[:2], b[:2]) for a, b in zip(path, path[1:]))
                               if path else None)
    return row


def _pool_map(fn, jobs):
    with Pool(WORKERS) as pool:
        return pool.map(fn, jobs)


def _save(name, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(_nan_to_none(rows), f, indent=1, allow_nan=False)
    print(f"raw rows: {path}")


def _nan_to_none(x):
    """NaN is not valid JSON; store it as null."""
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    return x


def _load(name):
    """Read rows saved by _save, turning null back into NaN so the
    summaries treat missing metrics as they did before saving."""
    with open(os.path.join(RESULTS_DIR, f"{name}.json")) as f:
        rows = json.load(f)
    return [{k: float("nan") if v is None else v for k, v in r.items()} for r in rows]


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def summarize_runs(rows):
    done = [r for r in rows if r.get("complete")]
    ran = [r for r in rows if "time_s" in r]
    hits = [r.get("body_hits", 0) + r.get("ball_hits", 0) for r in ran]
    return {
        "n": len(rows), "done": len(done), "no_plan": sum(1 for r in rows if r.get("no_plan")),
        "collisions": sum(hits), "runs_with_collision": sum(1 for h in hits if h),
        "time_s": _mean(r["time_s"] for r in done),
        "overhead_pct": _mean(100 * (r["body_path_len"] - 6.0) / 6.0 for r in done),
        "overhead_median_pct": _median(100 * (r["body_path_len"] - 6.0) / 6.0 for r in done),
        "replan_ms": _mean(r["replan_ms_mean"] for r in ran if "replan_ms_mean" in r),
        "replan_ms_max": max((r["replan_ms_max"] for r in ran if "replan_ms_max" in r), default=float("nan")),
        "obstacles": _mean(r["obstacles"] for r in ran),
        "moving": _mean(r["moving"] for r in ran),
        "energy_other_pct": _mean(100 * abs(r["other"]) / r["paddle_work"] for r in ran if r.get("paddle_work")),
        "binding_obstacle": _mean(r.get("binding_obstacle", 0.0) for r in ran if "replans" in r),
        "binding_turn_rate": _mean(r.get("binding_turn_rate", 0.0) for r in ran if "replans" in r),
        "binding_ball_speed": _mean(r.get("binding_ball_speed", 0.0) for r in ran if "replans" in r),
        "local_avoid": _mean(r.get("binding_local_avoid", 0.0) for r in ran if "replans" in r),
        "redirect_forced": _mean(r["redirect_forced_frac"] for r in ran if "redirect_forced_frac" in r),
    }


def exp_planners(n_seeds):
    planners = ["dwa", "dstar", "hybrid", "oracle"]
    rows = _pool_map(_run_quiet, [(s, p, "roam", {}) for p in planners for s in range(n_seeds)])
    _save("planners", rows)
    print(f"\n{'planner':8s} done  no-plan  coll  runs-w/coll  time(s)  overhead  replan mean/max (ms)")
    for p in planners:
        s = summarize_runs([r for r in rows if r["planner"] == p])
        print(f"{p:8s} {s['done']:2d}/{s['n']:<2d} {s['no_plan']:6d} {s['collisions']:5d} {s['runs_with_collision']:8d}"
              f"      {s['time_s']:6.1f}  {s['overhead_pct']:6.1f}%   {s['replan_ms']:.0f} / {s['replan_ms_max']:.0f}")
    print(f"\ncourses: {summarize_runs(rows)['obstacles']:.1f} obstacles, {summarize_runs(rows)['moving']:.1f} moving on average")
    print("\n% LaTeX rows: planner & done & collisions & time & replan")
    for p in planners:
        s = summarize_runs([r for r in rows if r["planner"] == p])
        replan = "---" if p == "oracle" else f"{s['replan_ms']:.0f} / {s['replan_ms_max']:.0f}"
        print(f"{p} & {s['done']}/{s['n']} & {s['collisions']} & {s['time_s']:.1f} & {replan} \\\\")


def exp_routes(n_seeds):
    """The dwa planner with three global-route searches on the same roaming
    courses: D* Lite (incremental repair), and A* and Dijkstra rerun from
    scratch at every contact. Everything else is shared, so differences in
    outcome come only from tie-breaking between equally short routes, and
    the cost of the route itself is what is being compared."""
    planners = ["dwa", "dwa_astar", "dwa_dijkstra"]
    rows = _pool_map(_run_quiet, [(s, p, "roam", {}) for p in planners for s in range(n_seeds)])
    _save("routes", rows)
    print("\n% route & done & coll & time & route ms mean/max & expansions/replan & replan ms mean/max")
    for p in planners:
        ran = [r for r in rows if r["planner"] == p and "time_s" in r]
        s = summarize_runs([r for r in rows if r["planner"] == p])
        exp = _mean(r["expansions"] / r["replans"] for r in ran)
        print(f"{p} & {s['done']}/{s['n']} & {s['collisions']} & {s['time_s']:.1f} & "
              f"{_mean(r['route_ms_mean'] for r in ran):.2f} / {max(r['route_ms_max'] for r in ran):.1f} & "
              f"{exp:.0f} & {s['replan_ms']:.0f} / {s['replan_ms_max']:.0f} \\\\")
    by = {(r["planner"], r["seed"]): r for r in rows}
    same = sum(1 for sd in range(n_seeds) if len({by[(p, sd)].get("outcome") for p in planners}) == 1)
    print(f"seeds with the same outcome under all three: {same}/{n_seeds}")


def exp_redirect(n_courses):
    rows = _pool_map(_plan_quiet, [(s,) for s in range(n_courses)])
    _save("redirect", rows)
    full_ok = [r for r in rows if r["full"] == "ok"]
    base_ok = [r for r in rows if r["no_redirect"] == "ok"]
    rescued = [r for r in rows if r["full"] == "ok" and r["no_redirect"] != "ok"]
    both = [r for r in rows if r["full"] == "ok" and r["no_redirect"] == "ok"]
    print(f"\n{len(rows)} raw courses ({_mean(r['obstacles'] for r in rows):.1f} obstacles, "
          f"{_mean(r['moving'] for r in rows):.1f} moving on average)")
    for label in ("full", "no_redirect"):
        reasons = {k: sum(1 for r in rows if r[label] == k) for k in ("ok", "body", "arm")}
        print(f"  {label:12s} solved {reasons['ok']:3d}  failed: no body path {reasons['body']:3d}, "
              f"body path but no arm sequence {reasons['arm']:3d}")
    print(f"  solved only with redirect: {len(rescued)}; solved only without: "
          f"{sum(1 for r in rows if r['full'] != 'ok' and r['no_redirect'] == 'ok')}")
    if both:
        print(f"  path length where both solve: full {_mean(r['full_len'] for r in both):.2f}m, "
              f"no-redirect {_mean(r['no_redirect_len'] for r in both):.2f}m")
    print(f"\n% LaTeX: full {len(full_ok)}/{len(rows)}, no-redirect {len(base_ok)}/{len(rows)}, rescued {len(rescued)}")


DENSITY_COUNTS = [0, 2, 4, 6, 8]
LOOKAHEAD_KNOB = "live_planning.LOOKAHEAD_BOUNCES"
REPLAN_BUDGET_MS = 300.0   # about one dribble cycle
VARIANT_STYLE = {"dwa": ("D* Lite + DWA (live)", "#2a78d6", "o"),
                 "oracle": ("Oracle (offline)", "#eb6834", "s")}
LOOKAHEAD_STYLE = ("#1baf7a", "^")   # third categorical slot, for the lookahead line


def _variant(r):
    return r.get("variant", r["planner"])


def _drawn(r):
    return r["overrides"]["N_OBSTACLES_RANGE"][0]


def variant_label(v):
    if v in VARIANT_STYLE:
        return VARIANT_STYLE[v][0]
    return f"D* Lite + DWA, {v.split('_la')[-1]}-bounce lookahead"


def variant_style(v):
    _, color, marker = VARIANT_STYLE.get(v, (None, *LOOKAHEAD_STYLE))
    return dict(color=color, marker=marker)


def density_variants(lookahead=None):
    """(name, planner, extra overrides) for each line of the sweep. With a
    lookahead depth, every job pins the depth explicitly, the plain live
    planner at 1: pool workers are reused, so a depth set by one job would
    otherwise leak into the next."""
    if not lookahead:
        return [("dwa", "dwa", {}), ("oracle", "oracle", {})]
    return [("dwa", "dwa", {LOOKAHEAD_KNOB: 1}), (f"dwa_la{lookahead}", "dwa", {LOOKAHEAD_KNOB: lookahead}),
            ("oracle", "oracle", {LOOKAHEAD_KNOB: 1})]


def density_name(terrain="flat", lookahead=None):
    parts = ["density"] + ([terrain.replace(":", "")] if terrain != "flat" else []) \
        + ([f"la{lookahead}"] if lookahead else [])
    return "_".join(parts)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials -- well-behaved
    at 0/n and n/n, unlike the normal approximation."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def density_table(rows):
    """One summary per (obstacles drawn, variant), with the proposal's
    Objective 5 metrics: completion, dribble cycles survived, path-length
    overhead (against the 6 m straight line and against the same
    variant's obstacle-free run), collisions, and redirect frequency."""
    counts = sorted({_drawn(r) for r in rows})
    out = []
    for v in dict.fromkeys(_variant(r) for r in rows):
        base = None
        for n in counts:
            sel = [r for r in rows if _variant(r) == v and _drawn(r) == n]
            if not sel:
                continue
            s = summarize_runs(sel)
            ran = [r for r in sel if "time_s" in r]
            lo, hi = wilson(s["done"], s["n"])
            outcomes = {k: sum(1 for r in sel if r.get("outcome") == k)
                        for k in ("finished", "timeout", "out_of_bounds", "dribble_lost")}
            outcomes["no_plan"] = s["no_plan"]
            attempts = [r["course_attempts"] for r in ran if "course_attempts" in r]
            row = {"drawn": n, "variant": v, "n": s["n"], "done": s["done"], "done_lo": lo, "done_hi": hi,
                   "obstacles": s["obstacles"], "moving": s["moving"],
                   "course_attempts": _mean(attempts),
                   "cycles": _mean(r["contacts"] for r in ran),
                   "cycles_failed": _mean(r["contacts"] for r in ran if not r.get("complete")),
                   "coll_per_run": s["collisions"] / len(ran) if ran else float("nan"),
                   "runs_with_collision": s["runs_with_collision"],
                   "overhead_median_pct": s["overhead_median_pct"], "time_s": s["time_s"],
                   "redirect": s["redirect_forced"] if v == "oracle" else s["binding_obstacle"],
                   **outcomes}
            if n == 0:
                base = row["overhead_median_pct"]
            row["overhead_vs_base_pp"] = row["overhead_median_pct"] - base if base is not None else float("nan")
            out.append(row)
    return out


def print_density(rows):
    table = density_table(rows)
    terrains = sorted({r.get("terrain", "flat") for r in rows if "terrain" in r}) or ["flat"]
    print(f"\nterrain: {', '.join(terrains)}")
    print(f"{'drawn':>5s} {'variant':9s} {'actual':>6s} {'draws':>5s} {'done':>6s} {'95% CI':>11s} "
          f"{'cycles':>6s} {'coll/run':>8s} {'over.':>6s} {'vs 0':>6s} {'time':>5s} {'redir':>5s}  fail: TO/OOB/lost/no-plan")
    for t in table:
        print(f"{t['drawn']:5d} {t['variant']:9s} {t['obstacles']:6.1f} {t['course_attempts']:5.1f} "
              f"{t['done']:3d}/{t['n']:<2d} {100 * t['done_lo']:4.0f}-{100 * t['done_hi']:3.0f}%  "
              f"{t['cycles']:6.0f} {t['coll_per_run']:8.2f} {t['overhead_median_pct']:5.1f}% {t['overhead_vs_base_pp']:+5.1f}"
              f" {t['time_s']:5.1f} {t['redirect']:5.0%}  {t['timeout']}/{t['out_of_bounds']}/{t['dribble_lost']}/{t['no_plan']}")
    by = {(t["drawn"], t["variant"]): t for t in table}
    counts = sorted({t["drawn"] for t in table})
    print("\n% LaTeX rows: obstacles (actual) & live done & cycles & coll/run & overhead & oracle done & overhead & redirect (live / oracle)")
    for n in counts:
        d, o = by.get((n, "dwa")), by.get((n, "oracle"))
        if d is None or o is None:
            continue
        print(f"{n} ({d['obstacles']:.1f}) & {d['done']}/{d['n']} & {d['cycles']:.0f} & {d['coll_per_run']:.2f} & "
              f"{d['overhead_median_pct']:.0f}\\% & {o['done']}/{o['n']} & {o['overhead_median_pct']:.0f}\\% & "
              f"{100 * d['redirect']:.0f}\\% / {100 * o['redirect']:.0f}\\% \\\\")
    for v in dict.fromkeys(t["variant"] for t in table):
        if v in VARIANT_STYLE:
            continue
        print(f"\n% LaTeX rows ({variant_label(v)}): obstacles & done & cycles & coll/run & overhead")
        for n in counts:
            d = by.get((n, v))
            if d is not None:
                print(f"{n} & {d['done']}/{d['n']} & {d['cycles']:.0f} & {d['coll_per_run']:.2f} & "
                      f"{d['overhead_median_pct']:.0f}\\% \\\\")
    return table


def plot_density(rows, out_paths):
    """Completion, collisions, and path overhead vs. obstacle count, one
    line per variant -- three small panels sharing an x axis rather than
    one chart with several y scales."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed (pip install matplotlib); skipping the figure")
        return
    table = density_table(rows)
    counts = sorted({t["drawn"] for t in table})
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": muted,
                         "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharex=True)
    panels = [("Courses finished (%)", lambda t: 100 * t["done"] / t["n"]),
              ("Collisions per run", lambda t: t["coll_per_run"]),
              ("Median path overhead (%)", lambda t: t["overhead_median_pct"])]
    for ax, (title, value) in zip(axes, panels):
        for v in dict.fromkeys(t["variant"] for t in table):
            sel = [t for t in table if t["variant"] == v]
            xs, ys = [t["drawn"] for t in sel], [value(t) for t in sel]
            style = variant_style(v)
            ax.plot(xs, ys, lw=2, ms=5, mec="white", mew=1, label=variant_label(v), **style)
            if title.startswith("Courses"):
                ax.fill_between(xs, [100 * t["done_lo"] for t in sel], [100 * t["done_hi"] for t in sel],
                                color=style["color"], alpha=0.12, lw=0)
        ax.set_title(title, fontsize=8, color=ink, loc="left")
        ax.set_xticks(counts)
        ax.set_xlabel("Obstacles on course")
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(pad=0.4, w_pad=1.2)
    for path in out_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=300)
        print(f"figure: {path}")
    plt.close(fig)


def density_figures(name):
    return [os.path.join(HERE, "figures", f"{name}.png"),
            os.path.join(HERE, "project_final", "figures", f"{name}.png")]


def _require_lookahead():
    import live_planning
    if not hasattr(live_planning, "LOOKAHEAD_BOUNCES"):
        raise SystemExit("live_planning.LOOKAHEAD_BOUNCES not found: implement the multi-bounce lookahead "
                         "(depth 1 = the current behaviour) before running a lookahead experiment")


def _check_terrain(terrain):
    from terrain import Terrain
    Terrain(terrain)   # fail here, once, on a bad spec -- not in every worker


def exp_density(n_seeds, terrain="flat", counts=DENSITY_COUNTS, lookahead=None):
    """Objective 5. The 0-obstacle row is the obstacle-free baseline (one
    empty course, so its seeds repeat the same run -- kept for a uniform
    table). Course draws rejected for having no static route are counted
    in course_attempts: denser courses are filtered harder, so completion
    is over courses with at least a static route, not over all draws.
    terrain runs the whole sweep on a sloped floor (terrain.py); lookahead
    adds the live planner with that many bounces of lookahead as a line."""
    _check_terrain(terrain)
    if lookahead:
        _require_lookahead()
    variants = density_variants(lookahead)
    jobs, names = [], []
    for n in counts:
        for name, planner, extra in variants:
            for s in range(n_seeds):
                jobs.append((s, planner, "roam", {"N_OBSTACLES_RANGE": (n, n), **extra}, {"terrain": terrain}))
                names.append(name)
    rows = _pool_map(_run_quiet, jobs)
    for row, name in zip(rows, names):
        row["variant"] = name
    name = density_name(terrain, lookahead)
    _save(name, rows)
    print_density(rows)
    plot_density(rows, density_figures(name))


def replot_density(terrain="flat", lookahead=None):
    name = density_name(terrain, lookahead)
    rows = _load(name)
    print_density(rows)
    plot_density(rows, density_figures(name))


def exp_lookahead(n_seeds, depths, terrain="flat"):
    """Stretch goal 2: the live planner (D* Lite + DWA) choosing each
    landing spot with k bounces of lookahead, for each k in depths, on the
    same courses. Depth 1 is the one-contact-at-a-time planner."""
    _require_lookahead()
    _check_terrain(terrain)
    jobs = [(s, "dwa", "roam", {LOOKAHEAD_KNOB: d}, {"terrain": terrain}) for d in depths for s in range(n_seeds)]
    rows = _pool_map(_run_quiet, jobs)
    _save("lookahead" + ("" if terrain == "flat" else "_" + terrain.replace(":", "")), rows)
    print_lookahead(rows, depths)


def print_lookahead(rows, depths):
    """Per depth: outcomes, how often no reachable arm angle was fully
    clear (the case lookahead should prevent), replan cost against the
    dribble cycle, and courses gained/lost against depth 1 seed by seed."""
    by_depth = {d: [r for r in rows if r["overrides"][LOOKAHEAD_KNOB] == d] for d in depths}
    done_at = {d: {r["seed"] for r in sel if r.get("complete")} for d, sel in by_depth.items()}
    ref = done_at.get(1, set())
    print(f"\n{'depth':>5s} done   coll  runs-w/coll  OOB  lost  TO  no-clear  forced-out  "
          f"replan mean/max (ms)  >budget  time(s)  vs depth 1")
    table = []
    for d, sel in by_depth.items():
        s = summarize_runs(sel)
        ran = [r for r in sel if "time_s" in r]
        oob = sum(1 for r in sel if r.get("outcome") == "out_of_bounds")
        lost = sum(1 for r in sel if r.get("outcome") == "dribble_lost")
        timeout = sum(1 for r in sel if r.get("outcome") == "timeout")
        no_clear = _mean(r.get("binding_no_clear_angle", 0.0) for r in ran)
        forced = _mean(r.get("binding_forced_out_of_bounds", 0.0) for r in ran)
        over_budget = sum(1 for r in ran if r.get("replan_ms_max", 0.0) > REPLAN_BUDGET_MS)
        gained, lost_vs = len(done_at[d] - ref), len(ref - done_at[d])
        print(f"{d:5d} {s['done']:2d}/{s['n']:<2d} {s['collisions']:5d} {s['runs_with_collision']:8d}     "
              f"{oob:3d} {lost:5d} {timeout:3d}   {no_clear:6.1%}     {forced:6.1%}     "
              f"{s['replan_ms']:6.0f} / {s['replan_ms_max']:6.0f}   {over_budget:5d}   {s['time_s']:6.1f}   "
              f"+{gained} / -{lost_vs}")
        table.append((d, s, oob, lost, no_clear, gained, lost_vs))
    print("\n% LaTeX rows: depth & done & collisions & OOB & lost & no clear angle & replan mean / max & vs depth 1")
    for d, s, oob, lost, no_clear, gained, lost_vs in table:
        vs = "---" if d == 1 else f"+{gained} / $-${lost_vs}"
        print(f"{d} & {s['done']}/{s['n']} & {s['collisions']} & {oob} & {lost} & {100 * no_clear:.1f}\\% & "
              f"{s['replan_ms']:.0f} / {s['replan_ms_max']:.0f} & {vs} \\\\")


def exp_robustness(n_seeds):
    from config import ROAM_TURN_RATE
    configs = [("no turns", "bounce", 0.0), ("random turns", "bounce", ROAM_TURN_RATE),
               ("no turns", "constant", 0.0), ("random turns", "constant", ROAM_TURN_RATE)]
    # Every override set explicitly in every job: pool workers are reused.
    jobs = [(s, "dwa", "roam", {"ROAM_TURN_RATE": rate, "live_planning.PREDICTION": pred})
            for _, pred, rate in configs for s in range(n_seeds)]
    rows = _pool_map(_run_quiet, jobs)
    _save("robustness", rows)
    print(f"\n{'obstacles':13s} {'prediction':10s} done   coll  runs-w/coll  out-of-bounds  dribble-lost  time(s)")
    for label, pred, rate in configs:
        sel = [r for r in rows if r["overrides"]["ROAM_TURN_RATE"] == rate and r["overrides"]["live_planning.PREDICTION"] == pred]
        s = summarize_runs(sel)
        oob = sum(1 for r in sel if r.get("outcome") == "out_of_bounds")
        lost = sum(1 for r in sel if r.get("outcome") == "dribble_lost")
        print(f"{label:13s} {pred:10s} {s['done']:2d}/{s['n']:<2d} {s['collisions']:5d} {s['runs_with_collision']:8d}"
              f"   {oob:10d}   {lost:10d}     {s['time_s']:6.1f}")


SLOPE_STAGES = "flat,decline:3,incline:3,decline:6,incline:6,decline:10,incline:10,rolling:6,rolling:10"


def exp_slopes(n_seeds, terrains, planner="dwa"):
    """Each terrain with both pushes on the same seeds' courses. 'landing'
    is how far each contact came down from where the previous push aimed
    it (the planner's intended point), so it isolates the dribble from the
    planning."""
    jobs = [(s, planner, "roam", {}, {"terrain": t, "push": push})
            for t in terrains for push in ("aware", "mirror") for s in range(n_seeds)]
    rows = _pool_map(_run_quiet, jobs)
    _save("slopes" if ",".join(terrains) == SLOPE_STAGES else "slopes_" + "_".join(t.replace(":", "") for t in terrains), rows)
    print_slopes(rows, terrains)


def print_slopes(rows, terrains):
    print(f"\n{'terrain':12s} {'push':6s} done   coll  out-of-bnds  lost  landing mean/p90 (mm)  tilt  v_down (m/s)  time(s)")
    table = []
    for t in terrains:
        for push in ("aware", "mirror"):
            sel = [r for r in rows if r.get("terrain") == t and r.get("push") == push]
            if not sel:
                continue
            s = summarize_runs(sel)
            ran = [r for r in sel if "time_s" in r]
            oob = sum(1 for r in sel if r.get("outcome") == "out_of_bounds")
            lost = sum(1 for r in sel if r.get("outcome") == "dribble_lost")
            land = [r["landing_err_mean"] for r in ran if r["landing_err_mean"] == r["landing_err_mean"]]
            p90 = [r["landing_err_p90"] for r in ran if r["landing_err_p90"] == r["landing_err_p90"]]
            tilt = max((r["paddle_tilt_max_deg"] for r in ran), default=float("nan"))
            vd = [r for r in ran if r["v_down_min"] == r["v_down_min"]]
            vds = (f"{min(r['v_down_min'] for r in vd):.2f}-{max(r['v_down_max'] for r in vd):.2f}" if vd else "  2.20 (fixed)")
            print(f"{t:12s} {push:6s} {s['done']:2d}/{s['n']:<2d} {s['collisions']:5d} {oob:8d}     {lost:4d}"
                  f"     {1000 * _mean(land):5.1f} / {1000 * _mean(p90):5.1f}      {tilt:4.0f}  {vds:>12s}  {s['time_s']:6.1f}")
            table.append((t, push, s, oob, lost, 1000 * _mean(land), tilt))
    print("\n% LaTeX rows: terrain & push & done & collisions & out of bounds & dribble lost & landing error (mm) & max tilt")
    for t, push, s, oob, lost, land, tilt in table:
        print(f"{t} & {push} & {s['done']}/{s['n']} & {s['collisions']} & {oob} & {lost} & {land:.1f} & {tilt:.0f} \\\\")


def main():
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["planners", "routes", "redirect", "density", "density-plot", "robustness",
                                               "slopes", "lookahead"])
    parser.add_argument("--seeds", type=int, default=None, help="seeds per configuration")
    parser.add_argument("--courses", type=int, default=60, help="raw courses for the redirect ablation")
    parser.add_argument("--terrains", type=str, default=SLOPE_STAGES,
                        help="comma-separated terrains for the slopes experiment")
    parser.add_argument("--terrain", type=str, default="flat",
                        help="one terrain (e.g. incline:6) for density, density-plot, and lookahead")
    parser.add_argument("--counts", type=str, default=",".join(map(str, DENSITY_COUNTS)),
                        help="comma-separated obstacle counts for density (e.g. 0,4,8 for a quick terrain check)")
    parser.add_argument("--lookahead", type=int, default=None,
                        help="density/density-plot: add the live planner with this many bounces of lookahead")
    parser.add_argument("--depths", type=str, default="1,2,3", help="comma-separated depths for lookahead")
    parser.add_argument("--workers", type=int, default=None, help=f"worker processes (default {WORKERS})")
    args = parser.parse_args()
    if args.workers:
        WORKERS = args.workers
    if args.experiment == "planners":
        exp_planners(args.seeds or 30)
    elif args.experiment == "routes":
        exp_routes(args.seeds or 30)
    elif args.experiment == "redirect":
        exp_redirect(args.courses)
    elif args.experiment == "robustness":
        exp_robustness(args.seeds or 60)
    elif args.experiment == "slopes":
        exp_slopes(args.seeds or 30, args.terrains.split(","))
    elif args.experiment == "density-plot":
        replot_density(args.terrain, args.lookahead)
    elif args.experiment == "lookahead":
        exp_lookahead(args.seeds or 60, [int(d) for d in args.depths.split(",")], args.terrain)
    else:
        exp_density(args.seeds or 20, args.terrain, [int(n) for n in args.counts.split(",")], args.lookahead)


if __name__ == "__main__":
    main()
