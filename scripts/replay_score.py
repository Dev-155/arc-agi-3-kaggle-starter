"""Offline RHAE scorer and scheduling simulator for Duck-harness runs.

Everything here works from artifacts a Kaggle *dry run* already produced
(benchmark.json), so scheduler changes can be evaluated for free instead of
by spending one of our 1/day competition submissions.

The scorer is validated against reality: `selftest` asserts our RHAE
reimplementation reproduces every final_score the harness recorded. Keep
that assert — it is the regression gate that makes the simulator credible.

    python scripts/replay_score.py selftest  <run_dir>
    python scripts/replay_score.py simulate  <run_dir> [--stall S] [--max M]
    python scripts/replay_score.py deadline  <run_dir> [--games 110] [--slots 28]

RHAE (arc_agi/scorecard.py): per completed level
`min((baseline/actions)^2 * 100, 115)`, averaged with 1-indexed level
weights, then clamped by the completed-weight fraction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LEVEL_SCORE_CAP = 115.0

# Kaggle's 9h wall clock, minus setup and a safety margin.
KAGGLE_WALL_S = 9 * 3600
SETUP_S = 600.0
MARGIN_S = 1200.0


def level_score(baseline: int, actions: int) -> float:
    if actions <= 0 or baseline <= 0:
        return 0.0
    return min((baseline / actions) ** 2 * 100.0, LEVEL_SCORE_CAP)


def game_score(baselines: list[int], actions_per_level: list[int],
               levels_completed: int) -> float:
    """Weighted mean over COMPLETED levels, clamped by completed-weight.

    `actions_per_level` is per-level (not cumulative) and its last non-zero
    entry is the level still IN PROGRESS — only the first
    `levels_completed` entries earn credit.
    """
    if not baselines or levels_completed <= 0:
        return 0.0
    total_w = sum(range(1, len(baselines) + 1))
    if total_w == 0:
        return 0.0
    earned = 0.0
    completed_w = 0
    for i in range(min(levels_completed, len(baselines),
                       len(actions_per_level))):
        actions = actions_per_level[i]
        if actions <= 0:
            continue
        w = i + 1
        earned += level_score(baselines[i], actions) * w
        completed_w += w
    return min(earned / total_w, completed_w / total_w * 100.0)


def load_runs(run_dir: Path) -> list[dict]:
    return json.loads((run_dir / "benchmark.json").read_text())["game_runs"]


def per_level_actions(run: dict) -> list[int]:
    return list(run.get("actions_per_level") or [])


def cmd_selftest(args) -> int:
    runs = load_runs(Path(args.run_dir))
    bad = []
    for r in runs:
        ours = game_score(r.get("base_actions_per_level") or [],
                          per_level_actions(r),
                          int(r.get("levels_completed") or 0))
        theirs = float(r.get("final_score", 0.0))
        if abs(ours - theirs) > 0.01:
            bad.append((r["game_id"], theirs, ours))
    print(f"checked {len(runs)} games, {len(bad)} mismatches")
    for gid, theirs, ours in bad:
        print(f"  {gid:18} recorded={theirs:8.2f}  ours={ours:8.2f}")
    if bad:
        raise SystemExit("RHAE reimplementation does NOT match the harness")
    print(f"mean RHAE = {sum(r['final_score'] for r in runs) / len(runs):.3f}")
    return 0


def completion_times(run: dict, run_dir: Path) -> list[float]:
    """Wall-clock seconds at which each level completed.

    The data is split across two artifacts and must be joined: `history`
    carries per-action `wallclock_seconds` but no level, while
    `artifacts/<game>_p0_events.jsonl` carries `level_completed` tagged
    with `action_num`. Join on the action index.
    """
    hist = [h for h in (run.get("history") or []) if isinstance(h, dict)]
    if not hist:
        return []
    events = run_dir / "artifacts" / f"{run['game_id']}_p0_events.jsonl"
    if not events.exists():
        return []
    times = []
    with events.open() as fh:
        for line in fh:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not e.get("level_completed"):
                continue
            n = int(e.get("action_num") or 0)
            # action_num is 1-based over the history list
            idx = min(max(n - 1, 0), len(hist) - 1)
            times.append(float(hist[idx].get("wallclock_seconds") or 0.0))
    return sorted(times)


def cmd_simulate(args) -> int:
    """Cost/benefit of abandoning stalled games and reinvesting the time.

    A game is abandoned T_STALL seconds after its last level completion;
    RHAE from levels it would have completed later is forfeited, and the
    freed game-seconds become budget for games still making progress.
    """
    run_dir = Path(args.run_dir)
    runs = load_runs(run_dir)
    forfeited = 0.0
    freed = 0.0
    total_seconds = 0.0
    no_timing = 0
    for r in runs:
        baselines = r.get("base_actions_per_level") or []
        actions = per_level_actions(r)
        times = completion_times(r, run_dir)
        elapsed = float(r.get("final_wallclock_seconds") or 0.0)
        total_seconds += elapsed
        if not times:
            no_timing += 1
            # never completed anything: abandoned at T_STALL from the start
            if elapsed > args.stall:
                freed += elapsed - args.stall
            continue
        kept = []
        cut_at = None
        for i, t in enumerate(times):
            prev = times[i - 1] if i else 0.0
            if t - prev > args.stall:
                cut_at = prev + args.stall
                break
            kept.append(i)
        done = int(r.get("levels_completed") or 0)
        full = game_score(baselines, actions, done)
        if cut_at is not None:
            forfeited += full - game_score(baselines, actions, len(kept))
            freed += max(0.0, elapsed - cut_at)
    n = len(runs)
    print(f"T_STALL={args.stall:.0f}s  T_MAX={args.max:.0f}s   ({n} games)")
    print(f"  forfeited RHAE : {forfeited / n:.3f} mean "
          f"({100 * forfeited / max(sum(r['final_score'] for r in runs), 1e-9):.1f}% of scored)")
    print(f"  freed time     : {freed:.0f}s of {total_seconds:.0f}s "
          f"({100 * freed / max(total_seconds, 1e-9):.1f}%)")
    if no_timing:
        print(f"  note: {no_timing} games had no per-level timing recorded; "
              f"treated as never-completing")
    return 0


def cmd_deadline(args) -> int:
    """Assert the adaptive cap can never blow the 9h wall clock.

    Worst case is NO game stalling: every game runs to T_MAX. Sweep the
    stall fraction and check the schedule still fits.
    """
    budget = KAGGLE_WALL_S - SETUP_S - MARGIN_S
    slot_seconds = budget * args.slots
    print(f"budget {budget:.0f}s x {args.slots} slots = {slot_seconds:.0f} "
          f"slot-seconds for {args.games} games")
    print(f"{'stall_frac':>11}{'T_MAX_affordable':>19}{'fits@7920':>11}")
    worst_ok = True
    for pct in range(0, 90, 10):
        frac = pct / 100.0
        stalled = args.games * frac
        productive = args.games - stalled
        used_by_stalled = stalled * args.stall
        avail = slot_seconds - used_by_stalled
        t_max = avail / productive if productive else float("inf")
        fits = t_max >= 7920
        worst_ok &= fits
        print(f"{frac:>11.1f}{t_max:>19.0f}{'yes' if fits else 'NO':>11}")
    if not worst_ok:
        raise SystemExit("schedule does NOT fit at some stall fraction")
    print("\nOK: adaptive cap never falls below the current 7920s at any "
          "stall fraction, and never exceeds the deadline.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("selftest", help="prove the RHAE scorer matches the harness")
    s.add_argument("run_dir")
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("simulate", help="cost/benefit of a stall-abandon policy")
    s.add_argument("run_dir")
    s.add_argument("--stall", type=float, default=4200.0)
    s.add_argument("--max", type=float, default=12000.0)
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("deadline", help="prove the schedule fits in 9h")
    s.add_argument("run_dir", nargs="?", default=".")
    s.add_argument("--games", type=int, default=110)
    s.add_argument("--slots", type=int, default=28)
    s.add_argument("--stall", type=float, default=4200.0)
    s.set_defaults(func=cmd_deadline)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
