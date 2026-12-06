"""Adaptive time controller for the Duck harness — unit-testable core.

The Duck gives every game a fixed 7920s. That is wrong in two directions
at once, and both cost score:

  * Over-subscribed. 110 hidden games over 28 slots is 3.93 waves; at
    7920s each that needs ~31.1k s against the ~30.6k s available after
    setup and safety margin. Games at the tail get cut by the global
    deadline, silently.
  * Misallocated. A game that has not completed a level in over an hour
    is very unlikely to complete one in the next hour, while a game
    still completing levels is the best use of a slot we have. Measured
    on our own dry run: abandoning at 4200s of no progress forfeits
    0.175 mean RHAE and frees 27% of all game-seconds.

So: abandon stalled games, and spend the freed time on games still
making progress — while never letting the schedule exceed the wall
clock. This module is the pure decision logic, kept separate from the
monkey-patching so it can be tested on a machine with no GPU.
"""
from __future__ import annotations

# Kaggle competition rerun wall clock.
WALL_S = 9 * 3600.0
SETUP_S = 600.0
SAFETY_S = 1200.0

T_STALL_S = 4200.0      # no level completed in this long -> abandon
T_MAX_FLOOR_S = 3600.0  # never cut a productive game shorter than this
T_MAX_CEIL_S = 14400.0  # never let one game hog more than this


def affordable_per_game(now_s: float, games_remaining: int, concurrency: int,
                        *, wall_s: float = WALL_S, setup_s: float = SETUP_S,
                        safety_s: float = SAFETY_S) -> float:
    """Seconds each still-unplayed game can afford, given the deadline.

    `now_s` is seconds since process start. Games are played in waves of
    `concurrency`, so the schedule needs ceil(remaining / concurrency)
    more waves and each wave costs the per-game budget.
    """
    if games_remaining <= 0 or concurrency <= 0:
        return T_MAX_CEIL_S
    deadline = wall_s - safety_s
    remaining = deadline - max(now_s, setup_s)
    if remaining <= 0:
        return 0.0
    waves = -(-games_remaining // concurrency)   # ceil division
    return remaining / waves


def adaptive_t_max(now_s: float, games_remaining: int, concurrency: int,
                   **kw) -> float:
    """Per-game cap for right now, clamped to sane bounds."""
    raw = affordable_per_game(now_s, games_remaining, concurrency, **kw)
    return max(T_MAX_FLOOR_S, min(T_MAX_CEIL_S, raw))


def should_abandon(elapsed_s: float, since_last_completion_s: float,
                   t_max_s: float, *, t_stall_s: float = T_STALL_S) -> bool:
    """True when this game should give up its slot.

    Two independent reasons: it has gone `t_stall_s` without completing a
    level, or it has used its (adaptive) share of the schedule.
    """
    if since_last_completion_s >= t_stall_s:
        return True
    return elapsed_s >= t_max_s


def _selftest() -> None:
    """Properties that must hold, or the controller can blow the deadline."""
    C = 28

    # 1. The current fixed 7920s really is over-subscribed for 110 games,
    #    which is the bug this controller exists to fix.
    assert affordable_per_game(0.0, 110, C) < 7920.0, "premise wrong"

    # 2. Never proposes a schedule that exceeds the deadline: budget per
    #    game times the number of waves must fit in the remaining time.
    for remaining in range(1, 200):
        for now in (0.0, 1000.0, 20000.0, 30000.0):
            t = affordable_per_game(now, remaining, C)
            waves = -(-remaining // C)
            fits = t * waves <= (WALL_S - SAFETY_S) - max(now, SETUP_S) + 1e-6
            assert fits, (remaining, now, t)

    # 3. Fewer games left => at least as much time each (monotone).
    prev = 0.0
    for remaining in range(200, 0, -1):
        t = affordable_per_game(0.0, remaining, C)
        assert t >= prev - 1e-9, (remaining, t, prev)
        prev = t

    # 4. Past the deadline, nothing is affordable; clamp still respects
    #    the floor so a live game is never killed mid-thought by arithmetic.
    assert affordable_per_game(WALL_S, 10, C) == 0.0
    assert adaptive_t_max(WALL_S, 10, C) == T_MAX_FLOOR_S

    # 5. Abandonment triggers on stall and on budget, not otherwise.
    assert should_abandon(1000.0, 5000.0, 9000.0)      # stalled
    assert should_abandon(9500.0, 100.0, 9000.0)       # out of budget
    assert not should_abandon(1000.0, 100.0, 9000.0)   # productive

    # 6. A stalled-heavy field buys real time for the survivors.
    lots_stalled = affordable_per_game(0.0, 40, C)
    none_stalled = affordable_per_game(0.0, 110, C)
    assert lots_stalled > none_stalled

    print("scheduler selftest: all properties hold")
    print(f"  110 games @28 slots -> {affordable_per_game(0.0, 110, C):.0f}s/game "
          f"(current fixed config uses 7920s -> over-subscribed)")
    for rem in (110, 82, 55, 28):
        print(f"  {rem:>4} games remaining -> t_max {adaptive_t_max(0.0, rem, C):.0f}s")


if __name__ == "__main__":
    _selftest()
