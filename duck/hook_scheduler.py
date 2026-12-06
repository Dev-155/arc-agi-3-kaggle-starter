
# ============================================================================
# ADAPTIVE TIME CONTROLLER
# ----------------------------------------------------------------------------
# The stock harness gives every game a fixed 7920s. Measured against the real
# schedule that is wrong in both directions:
#   * over-subscribed - 110 games / 28 slots = 3.93 waves x 7920s = ~31.1k s,
#     against ~30.6k s available after setup and safety margin, so tail games
#     get cut by the global deadline;
#   * misallocated - on our own dry run, abandoning a game 4200s after its
#     last level completion forfeits 0.175 mean RHAE and frees 27% of all
#     game-seconds, which productive games can use instead.
# So: abandon stalled games, give the freed time to games still completing
# levels, and never let the schedule exceed the wall clock.
#
# The decision logic mirrors duck/scheduler.py in the repo, whose property
# self-test proves the schedule always fits. Every hook below is wrapped so
# that ANY failure falls back to stock behaviour - a scheduler bug must never
# cost us a run.
# ============================================================================
import threading as _sched_threading
import time as _sched_time

import inference.framework.solver as _sched_solver

_SCHED_WALL_S = 9 * 3600.0
_SCHED_SETUP_S = 600.0
_SCHED_SAFETY_S = 1200.0
_SCHED_T_STALL_S = 4200.0
_SCHED_T_MAX_FLOOR_S = 3600.0
_SCHED_T_MAX_CEIL_S = 14400.0


def _sched_affordable_per_game(now_s, games_remaining, concurrency):
    if games_remaining <= 0 or concurrency <= 0:
        return _SCHED_T_MAX_CEIL_S
    remaining = (_SCHED_WALL_S - _SCHED_SAFETY_S) - max(now_s, _SCHED_SETUP_S)
    if remaining <= 0:
        return 0.0
    waves = -(-games_remaining // concurrency)
    return remaining / waves


def _sched_adaptive_t_max(now_s, games_remaining, concurrency):
    raw = _sched_affordable_per_game(now_s, games_remaining, concurrency)
    return max(_SCHED_T_MAX_FLOOR_S, min(_SCHED_T_MAX_CEIL_S, raw))


_SCHED = {
    "t0": _sched_time.time(),
    "total": None,          # filled in below from bm
    "finished": 0,
    "concurrency": 28,
    "lock": _sched_threading.Lock(),
    "start": {},            # session id -> run-relative start seconds
    "last_completion": {},  # session id -> run-relative seconds
    "levels": {},           # session id -> levels_completed high-water mark
    "retired": set(),
    "reasons": {},
}

try:
    _SCHED["total"] = int(len(bm.games)) * max(1, int(getattr(bm, "n_passes", 1)))
    _SCHED["concurrency"] = int(getattr(bm.solver, "concurrency", 28) or 28)
except Exception as _exc:                                  # noqa: BLE001
    print(f"[sched] could not read bm ({_exc}); using defaults")

_sched_orig_should_stop = _sched_solver._HarnessGameSession.should_stop


def _sched_should_stop(self):
    # Stock terminations first: run state, stop event, WIN, max_actions.
    try:
        if _sched_orig_should_stop(self):
            _sched_retire(self, "stock")
            return True
    except Exception:                                      # noqa: BLE001
        raise                                              # never mask these

    try:
        sid = id(self)
        now = _sched_time.time() - _SCHED["t0"]
        with _SCHED["lock"]:
            started = _SCHED["start"].setdefault(sid, now)
            # A level completion resets the stall clock.
            levels = int(getattr(self.game.current_state, "levels_completed", 0))
            if levels > _SCHED["levels"].get(sid, -1):
                _SCHED["levels"][sid] = levels
                _SCHED["last_completion"][sid] = now
            last = _SCHED["last_completion"].setdefault(sid, started)
            remaining = max(1, (_SCHED["total"] or 1) - _SCHED["finished"])
            t_max = _sched_adaptive_t_max(now, remaining, _SCHED["concurrency"])

        elapsed = now - started
        since = now - last
        if since >= _SCHED_T_STALL_S:
            _sched_retire(self, f"stalled {since:.0f}s without a level")
            return True
        if elapsed >= t_max:
            _sched_retire(self, f"budget {elapsed:.0f}s >= t_max {t_max:.0f}s")
            return True
    except Exception as exc:                               # noqa: BLE001
        print(f"[sched] controller error, falling back to stock: {exc!r}")
    return False


def _sched_retire(self, reason):
    try:
        sid = id(self)
        with _SCHED["lock"]:
            if sid in _SCHED["retired"]:
                return
            _SCHED["retired"].add(sid)
            _SCHED["finished"] += 1
            done = _SCHED["finished"]
            total = _SCHED["total"]
        if reason != "stock":
            gid = getattr(getattr(self, "game", None), "game_id", "?")
            print(f"[sched] {gid}: {reason} ({done}/{total} retired)")
    except Exception:                                      # noqa: BLE001
        pass


_sched_solver._HarnessGameSession.should_stop = _sched_should_stop
print(f"[sched] adaptive controller armed: {_SCHED['total']} game-runs, "
      f"concurrency {_SCHED['concurrency']}, stall {_SCHED_T_STALL_S:.0f}s, "
      f"t_max {_sched_adaptive_t_max(0.0, _SCHED['total'] or 110, _SCHED['concurrency']):.0f}s "
      f"(stock was a fixed 7920s)")
