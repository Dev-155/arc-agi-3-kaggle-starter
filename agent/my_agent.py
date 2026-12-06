"""Graph-explorer agent for ARC-AGI-3.

Strategy (modeled on the preview-winning non-LLM "just explore" approach,
plus Reki's click heuristics, tuned via white-box study of local games):

  - Hash each board state into a node of a state-transition graph;
    edges are (state, action) -> state.
  - HUD noise is masked out of the hash two ways: per-cell change
    frequency (fast blinkers) and whole rows/cols near the border that
    change on nearly every action (depleting energy bars, step
    counters). Only edge lines qualify — a moving sprite makes its own
    interior lines "hot". The mask only ever GROWS, and every growth
    re-keys the stored graph — otherwise each mask change silently
    fragments the state space.
  - In each state, try untested actions first. ACTION6 clicks aim at
    connected-component centroids (small / rare-colored first — real
    buttons are tiny), never at masked HUD cells.
  - Deadness is evidence-based (tried >= N times, never changed
    anything), not streak-based — a maze produces long runs of wall
    bumps from a perfectly good direction key. Dead moves get a
    periodic retry probe.
  - When the current state has nothing untested, BFS the known graph to
    the nearest state that does (RESET is a 1-cost edge to level start).
  - GAME_OVER: the killing (state, action) is retried once (the first
    death may be resource exhaustion, not the move's fault) and banned
    on a second death.
  - Each level gets a fresh brain (mechanics change between levels).
  - Stop only on WIN or the wall-clock guard: actions spent after a
    completed level never hurt that level's recorded score.

Kaggle-runtime hardening (~110 game threads share one process for ~8h):
  - take_action / frame conversion never raise: a transient gateway
    failure becomes a RESET-retry instead of silently killing the
    game's thread for the rest of the run.
  - The shared GameAction singletons are never read by the framework on
    our behalf: action payloads are per-instance and passed straight to
    env.step(), so threads cannot clobber each other's click coords.
  - Recording is disabled (110 unbounded JSONL streams can fill disk).
  - State keys are 16-byte digests; per-brain grid storage is capped.

Contract (enforced by the ARC-AGI-3-Agents framework):
  - Subclass `agents.agent.Agent`, class named `MyAgent`.
  - Implement `is_done(frames, latest_frame) -> bool`.
  - Implement `choose_action(frames, latest_frame) -> GameAction`.
"""
from __future__ import annotations

import hashlib
import random
import time
import zlib
from collections import defaultdict, deque
from typing import Any, Optional

import numpy as np

try:
    # C-coded labeling releases the GIL: with ~110 game threads in one
    # process on Kaggle, pure-Python flood fill serializes everyone.
    from scipy import ndimage as _ndimage
except Exception:  # scipy is on the Kaggle image; local fallback stays pure
    _ndimage = None

from arcengine import FrameData, FrameDataRaw, GameAction, GameState

# When run inside the ARC-AGI-3-Agents framework (locally or on Kaggle)
# the `agents` package is on sys.path, so this import resolves.
from agents.agent import Agent

GRID = 64
NOISE_SENTINEL = 99          # replaces masked cells before hashing (colors are 0..15)
MASK_REFRESH_EVERY = 16      # transitions between noise-mask recomputes
NOISE_FREQ = 0.35            # cell changing in >=35% of transitions is HUD noise
LINE_NOISE_FREQ = 0.5        # edge row/col changing in >=50% of transitions is a bar
EDGE_BAND = 3                # only rows/cols this close to the border can be a HUD bar
# Fill-bar fingerprint (applies to ALL lines, not just the edge band): a
# budget/energy bar's LINE changes on many transitions while each CELL
# almost never changes, and each change is a tiny advancing frontier.
BAR_LINE_FREQ = 0.4
BAR_CELL_FREQ_MAX = 0.06
BAR_AVG_CELLS = 2.0
# Ratchet-line fingerprint: a bar that only moves when the player spends a
# resource has LOW line frequency (the freq fingerprint misses it), but its
# cells only ever transition one way — a moving sprite's cells flip back and
# forth almost immediately. Change COUNT (not freq) is the evidence gate.
RATCHET_MIN_CHANGES = 8
PROVEN_HEAD = 2              # proven clicks tried before the simple actions
PROBE_EVERY_EFF = 4          # effective clicks between simple-action probes
MIN_OBS_FOR_MASK = 10        # don't trust frequencies before this many transitions
NOVELTY_BARREN_TRIES = 8     # global tries with zero novel states -> deprioritize
OFFSET_CLICK_BBOX_MAX = 8    # components this small also get compass offset clicks
SOFT_NOOP_CELLS = 2          # click changing <= this many unmasked cells did nothing
NOOP_COORD_TRIES = 2         # strict-no-op coord tries before it is deprioritized
DEAD_MIN_TRIES = 6           # tries before a move can be declared dead...
DEAD_RETRY_EVERY = 60        # ...and actions between retry probes of dead moves
DANGER_FATAL_AT = 2          # deaths on the same (state, action) before it's banned
MOMENTUM_SAFE_DEATHS = 16    # level deaths below this: momentum is deterministic
MAX_CLICK_TARGETS = 24       # click candidates per state
STUCK_RANDOM_AFTER = 250     # actions with no new state before we add randomness
MAX_REMEMBERED_STATES = 20_000   # per-brain cap on stored grids/segment caches

VALID_ACTION_IDS = {1, 2, 3, 4, 5, 6, 7}
SIMPLE_ACTION_IDS = (1, 2, 3, 4, 5, 7)

# Anchored at import, not per-agent __init__: on Kaggle all ~110 agents are
# constructed near process start, but the deadline must be process-global.
_PROCESS_T0 = time.time()


def _sanitize_avail(raw: Any) -> set[int]:
    """Gateway sends raw ints, local sends enum-likes; junk must not crash us."""
    out: set[int] = set()
    for a in raw or []:
        try:
            v = int(a.value) if hasattr(a, "value") else int(a)
        except (TypeError, ValueError):
            continue
        if v in VALID_ACTION_IDS:
            out.add(v)
    return out or {1, 2, 3, 4, 5, 6}


def _segments(grid: np.ndarray, skip: Optional[np.ndarray] = None) -> list[dict]:
    """4-connected same-color components with centroid + signature.

    `skip` marks cells (e.g. HUD) that must not seed or join a component.
    """
    if _ndimage is not None:
        return _segments_scipy(grid, skip)
    seen = np.zeros(grid.shape, dtype=bool) if skip is None else skip.copy()
    color_counts = np.bincount(grid.ravel().astype(np.int64), minlength=256)
    segs: list[dict] = []
    rows, cols = grid.shape
    for r in range(rows):
        for c in range(cols):
            if seen[r, c]:
                continue
            color = int(grid[r, c])
            q = deque([(r, c)])
            seen[r, c] = True
            cells = [(r, c)]
            while q:
                y, x = q.popleft()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < rows and 0 <= nx < cols and not seen[ny, nx] \
                            and int(grid[ny, nx]) == color:
                        seen[ny, nx] = True
                        q.append((ny, nx))
                        cells.append((ny, nx))
            ys = [y for y, _ in cells]
            xs = [x for _, x in cells]
            size = len(cells)
            h, w = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
            segs.append({
                "color": color,
                "size": size,
                "centroid": (sum(ys) // size, sum(xs) // size),
                # signature groups "the same kind of thing" across states
                "sig": (color, h, w, min(size, 64)),
                # small * rare = button-like; lower is more clickable
                "priority": size * int(color_counts[color]),
            })
    segs.sort(key=lambda s: s["priority"])
    return segs


def _segments_scipy(grid: np.ndarray,
                    skip: Optional[np.ndarray]) -> list[dict]:
    """Vectorized equivalent of the pure-Python flood fill above."""
    color_counts = np.bincount(grid.ravel().astype(np.int64), minlength=256)
    consider = np.ones(grid.shape, dtype=bool) if skip is None \
        or skip.shape != grid.shape else ~skip
    segs: list[dict] = []
    for color in np.unique(grid[consider]) if consider.any() else []:
        m = (grid == color) & consider
        labels, n = _ndimage.label(m)   # default structure = 4-connectivity
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        slices = _ndimage.find_objects(labels)
        sizes = _ndimage.sum_labels(m, labels, idx)
        coms = _ndimage.center_of_mass(m, labels, idx)
        for i, sl in enumerate(slices):
            if sl is None:
                continue
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            size = int(sizes[i])
            segs.append({
                "color": int(color),
                "size": size,
                "centroid": (int(coms[i][0]), int(coms[i][1])),
                "sig": (int(color), h, w, min(size, 64)),
                "priority": size * int(color_counts[int(color)]),
            })
    segs.sort(key=lambda s: s["priority"])
    return segs


class LevelBrain:
    """All exploration state for one level of one game."""

    def __init__(self, level: int, parent: Optional["LevelBrain"] = None) -> None:
        self.level = level
        self.change_counts = np.zeros((GRID, GRID), dtype=np.int32)
        self.row_change_counts = np.zeros(GRID, dtype=np.int32)
        self.col_change_counts = np.zeros(GRID, dtype=np.int32)
        self.row_cells_total = np.zeros(GRID, dtype=np.int64)
        self.col_cells_total = np.zeros(GRID, dtype=np.int64)
        self.inc_seen = np.zeros((GRID, GRID), dtype=bool)
        self.dec_seen = np.zeros((GRID, GRID), dtype=bool)
        self.transitions = 0
        self.changed_transitions = 0     # transitions where any cell changed
        self.mask = np.zeros((GRID, GRID), dtype=bool)
        self.action_use: dict[int, int] = defaultdict(int)   # diversity ordering
        # graph[state][asig] = next_state; asig = ("s", id) or ("c", row, col)
        self.graph: dict[bytes, dict[tuple, bytes]] = defaultdict(dict)
        self.untried: dict[bytes, list[tuple]] = {}
        self.grids: dict[bytes, np.ndarray] = {}             # key -> raw grid
        self.segs: dict[bytes, list[dict]] = {}              # key -> segment cache
        self.danger: dict[tuple[bytes, tuple], int] = {}     # plain dict: read via .get
        # deadness: table[k] = [tries, times_it_changed_something]
        self.dead_simple: dict[int, list] = defaultdict(lambda: [0, 0])
        self.dead_click: dict[tuple, list] = defaultdict(lambda: [0, 0])
        self.dead_coord: dict[tuple, list] = defaultdict(lambda: [0, 0])
        # novelty yield: table[k] = [tries, novel_states_produced] — undo and
        # selection-cyclers change pixels forever without ever finding novelty
        self.nyield: dict[Any, list] = defaultdict(lambda: [0, 0])
        # click grammar: bigram[(sigA, sigB)] = [tries, worked] for a click of
        # kind B right after an EFFECTIVE click of kind A
        self.bigram: dict[tuple, list] = defaultdict(lambda: [0, 0])
        self.untried_backlog: dict[bytes, list[tuple]] = {}
        self.click_sig_at: dict[tuple[bytes, tuple], tuple] = {}
        self.start_key: Optional[bytes] = None
        self.deaths = 0                                      # GAME_OVERs at this level
        self.last_new_state_age = 0
        self.actions_here = 0
        self._dead_rotor = 0
        if parent is not None:
            self._inherit(parent)

    def _inherit(self, parent: "LevelBrain") -> None:
        """Carry GAME-level knowledge across levels; per-state stays fresh.

        Later levels carry higher score weights, so relearning the HUD mask,
        which actions ever do anything, and the click grammar from scratch on
        every level throws away exactly the knowledge that pays most. Wrong
        carryover self-heals: dead moves get periodic retry probes and the
        mask only ever grows through the same re-key path.
        """
        self.mask = parent.mask.copy()
        for mine, theirs in ((self.dead_simple, parent.dead_simple),
                             (self.dead_click, parent.dead_click),
                             (self.dead_coord, parent.dead_coord),
                             (self.nyield, parent.nyield),
                             (self.bigram, parent.bigram)):
            for k, v in theirs.items():
                mine[k] = [v[0], v[1]]

    # -- state hashing --------------------------------------------------
    def masked_bytes(self, grid: np.ndarray) -> bytes:
        g = grid.astype(np.int16)
        if self.mask.shape == g.shape:
            g[self.mask] = NOISE_SENTINEL
        return g.tobytes()

    def state_key(self, grid: np.ndarray) -> bytes:
        return hashlib.blake2b(self.masked_bytes(grid), digest_size=16).digest()

    def remember(self, key: bytes, grid: np.ndarray) -> None:
        if key not in self.grids and len(self.grids) < MAX_REMEMBERED_STATES:
            self.grids[key] = grid.astype(np.int16)

    def observe_transition(self, prev: np.ndarray, cur: np.ndarray) -> int:
        """Update noise stats; return count of changed *unmasked* cells."""
        if prev.shape != cur.shape:
            return -1
        changed = prev != cur
        if changed.shape == (GRID, GRID):
            if changed.any():
                self.changed_transitions += 1
            self.inc_seen |= cur > prev
            self.dec_seen |= cur < prev
            self.change_counts += changed
            self.row_change_counts += changed.any(axis=1)
            self.col_change_counts += changed.any(axis=0)
            self.row_cells_total += changed.sum(axis=1)
            self.col_cells_total += changed.sum(axis=0)
            self.transitions += 1
            if self.transitions >= MIN_OBS_FOR_MASK and \
                    self.transitions % MASK_REFRESH_EVERY == 0:
                self._refresh_mask()
            return int(np.count_nonzero(changed & ~self.mask))
        return int(np.count_nonzero(changed))

    def _refresh_mask(self) -> None:
        t = self.transitions
        mask = (self.change_counts / t) >= NOISE_FREQ
        # HUD bars/counters tick when actions DO something. In no-op-heavy
        # games (free clicks on empty space) measuring line frequencies
        # against ALL transitions dilutes them below threshold forever, so
        # every effective move mints a fresh "state" and exploration loops.
        # Lines are judged against transitions where anything changed at all.
        te = self.changed_transitions
        denom = te if te >= MIN_OBS_FOR_MASK else t
        # Depleting bars / tickers change their row (or col) nearly every
        # step while each individual cell changes rarely — mask whole lines,
        # but only near the border: a moving sprite heats interior lines.
        edge = list(range(EDGE_BAND)) + list(range(GRID - EDGE_BAND, GRID))
        two_way = self.inc_seen & self.dec_seen
        for counts, cells_total, cell_counts, axis in (
                (self.row_change_counts, self.row_cells_total,
                 self.change_counts, 0),
                (self.col_change_counts, self.col_cells_total,
                 self.change_counts.T, 1)):
            freq = counts / denom
            for i in edge:
                if freq[i] >= LINE_NOISE_FREQ:
                    if axis == 0:
                        mask[i, :] = True
                    else:
                        mask[:, i] = True
            # Fill-bar fingerprint, ANY line (interior bars exist): the line
            # changes often, each cell almost never, and each change is a
            # 1-2 cell advancing frontier. A moving sprite fails all three.
            cell_freq_max = cell_counts.max(axis=1) / denom
            avg_cells = cells_total / np.maximum(counts, 1)
            bar = (freq >= BAR_LINE_FREQ) & (cell_freq_max <= BAR_CELL_FREQ_MAX) \
                & (avg_cells <= BAR_AVG_CELLS)
            # Ratchet lines: enough 1-2 cell changes, no cell ever changed
            # in both directions — a resource bar that only depletes. Uses a
            # change COUNT so a rarely-ticking bar still qualifies. Only
            # UNMASKED cells count as evidence: a bar row's cells must not
            # drag their whole columns into the mask after it is caught.
            if axis == 0:
                tw_line = two_way.any(axis=1)
                unmasked_changes = (cell_counts * ~self.mask).sum(axis=1)
            else:
                tw_line = two_way.any(axis=0)
                unmasked_changes = (cell_counts * ~self.mask.T).sum(axis=1)
            bar |= (unmasked_changes >= RATCHET_MIN_CHANGES) \
                & (cell_freq_max <= BAR_CELL_FREQ_MAX) \
                & (avg_cells <= BAR_AVG_CELLS) & ~tw_line
            for i in np.flatnonzero(bar):
                if axis == 0:
                    mask[i, :] = True
                else:
                    mask[:, i] = True
        mask |= self.mask  # monotone: masked stays masked
        if not np.array_equal(mask, self.mask):
            self.mask = mask
            self._rekey()

    def _rekey(self) -> None:
        """Mask grew: recompute every stored state's key, merging collisions.

        Without this, each mask change silently fragments the graph
        (measured: masking produced MORE unique states than raw grids).
        """
        mapping = {old: self.state_key(g) for old, g in self.grids.items()}
        graph: dict[bytes, dict[tuple, bytes]] = defaultdict(dict)
        for old, edges in self.graph.items():
            src = mapping.get(old, old)
            for asig, dst in edges.items():
                graph[src][asig] = mapping.get(dst, dst)
        self.graph = graph
        untried: dict[bytes, list[tuple]] = {}
        for old, lst in self.untried.items():
            new = mapping.get(old, old)
            if new in untried:
                seen_sigs = set(untried[new])
                untried[new].extend(a for a in lst if a not in seen_sigs)
            else:
                untried[new] = list(lst)
        self.untried = untried
        backlog: dict[bytes, list[tuple]] = {}
        for old, lst in self.untried_backlog.items():
            new = mapping.get(old, old)
            backlog.setdefault(new, []).extend(
                a for a in lst if a not in backlog.get(new, []))
        self.untried_backlog = backlog
        danger: dict[tuple[bytes, tuple], int] = {}
        for (k, a), v in self.danger.items():
            nk = (mapping.get(k, k), a)
            danger[nk] = max(danger.get(nk, 0), v)  # a banned edge stays banned
        self.danger = danger
        self.click_sig_at = {
            (mapping.get(k, k), a): v for (k, a), v in self.click_sig_at.items()}
        grids: dict[bytes, np.ndarray] = {}
        for old, g in self.grids.items():
            grids.setdefault(mapping.get(old, old), g)
        self.grids = grids
        segs: dict[bytes, list[dict]] = {}
        for old, s in self.segs.items():
            segs.setdefault(mapping.get(old, old), s)
        self.segs = segs
        if self.start_key is not None:
            self.start_key = mapping.get(self.start_key, self.start_key)

    # -- candidate generation -------------------------------------------
    def segments_for(self, key: bytes, grid: np.ndarray) -> list[dict]:
        segs = self.segs.get(key)
        if segs is None:
            skip = self.mask if self.mask.shape == grid.shape else None
            segs = _segments(grid, skip=skip)
            if len(self.segs) < MAX_REMEMBERED_STATES:
                self.segs[key] = segs
        return segs

    def _barren(self, k: Any) -> bool:
        tries, novel = self.nyield[k]
        return tries >= NOVELTY_BARREN_TRIES and novel == 0

    def _noop_coord(self, rc: tuple) -> bool:
        """Coord clicked >= NOOP_COORD_TRIES times, never changed a pixel.

        Strict no-ops propagate globally: a NEW state's first batch and
        backlog front must not re-run the dozens of decoy coordinates the
        agent already proved inert — never-yet-tried coordinates go first.
        (Ordering only: the coord stays in the backlog and dead-probe.)
        """
        tries, worked = self.dead_coord[rc]
        return tries >= NOOP_COORD_TRIES and worked == 0

    def ensure_candidates(self, key: bytes, grid: np.ndarray,
                          avail: set[int], age: int) -> None:
        if key in self.untried:
            return
        cands: list[tuple] = []
        for aid in SIMPLE_ACTION_IDS:
            if aid in avail and not self._dead(self.dead_simple, aid, age) \
                    and not self._barren(("s", aid)):
                # least-globally-used first, so fresh states cycle actions
                cands.append((("s", aid), self.action_use[aid]))
        backlog: list[tuple] = []
        suspect_backlog: list[tuple] = []
        if 6 in avail:
            usable: list[dict] = []
            taken: set[tuple] = set()
            for seg in self.segments_for(key, grid):
                r, c = seg["centroid"]
                if self.mask.shape == grid.shape and self.mask[r, c]:
                    continue  # never click the score display
                if ("c", r, c) in taken:
                    continue  # two segments sharing a centroid: keep the best
                taken.add(("c", r, c))
                usable.append(seg)
            # Round-robin by signature: one representative of every KIND of
            # object first — dozens of identical decoys must not be able to
            # crowd the only real button out of the candidate list.
            first_of_sig: list[dict] = []
            rest: list[dict] = []
            sigs_seen: set[tuple] = set()
            for seg in usable:
                if seg["sig"] in sigs_seen:
                    rest.append(seg)
                else:
                    sigs_seen.add(seg["sig"])
                    first_of_sig.append(seg)
            ordered = first_of_sig + rest
            for idx, seg in enumerate(ordered):
                r, c = seg["centroid"]
                asig = ("c", r, c)
                self.click_sig_at[(key, asig)] = seg["sig"]
                suspect = self._dead(self.dead_click, seg["sig"], age) or \
                    self._dead(self.dead_coord, (r, c), age) or \
                    self._barren(("c", seg["sig"])) or \
                    self._noop_coord((r, c))
                if idx < MAX_CLICK_TARGETS and not suspect:
                    rank = 10 + seg["priority"]
                    # Proven interactive elements first: a click whose coord
                    # or kind has already changed the board outranks both
                    # untested clicks and the simple-action round-robin.
                    if self.dead_coord[(r, c)][1] > 0 or \
                            self.dead_click[seg["sig"]][1] > 0:
                        rank = -1_000_000 + seg["priority"]
                    cands.append((asig, rank))
                elif suspect:
                    # dead things are the LAST resort, after offsets too
                    suspect_backlog.append(asig)
                else:
                    # progressive widening: tried only after the first batch
                    # (and the whole screen stays reachable eventually)
                    backlog.append(asig)
            # Nudge primitive: small components also get compass offset
            # clicks just outside their bbox (some games move an object
            # toward/away from a nearby click; centroids can't express it).
            # All offsets share one synthetic signature so the game-level
            # verdict "nudging does nothing here" can be learned and the
            # endless fresh offset coords around moving objects culled.
            if not self._dead(self.dead_click, ("off",), age):
                for seg in ordered[:6]:
                    h, w = seg["sig"][1], seg["sig"][2]
                    if max(h, w) > OFFSET_CLICK_BBOX_MAX:
                        continue
                    r, c = seg["centroid"]
                    d = max(h, w) // 2 + 4
                    for dr, dc in ((-d, 0), (d, 0), (0, -d), (0, d),
                                   (-d, -d), (-d, d), (d, -d), (d, d)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < GRID and 0 <= cc < GRID and \
                                not (self.mask.shape == grid.shape
                                     and self.mask[rr, cc]) \
                                and ("c", rr, cc) not in taken:
                            taken.add(("c", rr, cc))
                            self.click_sig_at[(key, ("c", rr, cc))] = ("off",)
                            backlog.append(("c", rr, cc))
        # never-yet-tried coordinates promote before proven no-ops
        backlog.sort(key=lambda a: self._noop_coord((a[1], a[2])))
        backlog.extend(suspect_backlog)
        # Exploit-first: once ANY click here is proven interactive, untested
        # clicks yield the first batch to it (they stay reachable — the
        # backlog is promoted the moment the proven batch is exhausted).
        have_proven = any(rank < 0 for _, rank in cands)
        if have_proven:
            unproven = [asig for asig, rank in
                        sorted(cands, key=lambda t: t[1])
                        if asig[0] == "c" and rank >= 0]
            cands = [t for t in cands if t[0][0] != "c" or t[1] < 0]
            backlog = unproven + backlog
        cands.sort(key=lambda t: t[1])
        lst = [asig for asig, _ in cands]
        if have_proven:
            # Effective clicks usually LEAVE the state, so a long proven
            # batch starves the simple actions (submit/undo keys) — they
            # would only fire after many revisits. Interleave: a couple of
            # proven clicks, then the simple actions, then the rest.
            clicks = [a for a in lst if a[0] == "c"]
            simples = [a for a in lst if a[0] == "s"]
            lst = clicks[:PROVEN_HEAD] + simples + clicks[PROVEN_HEAD:]
        self.untried[key] = lst
        if backlog:
            self.untried_backlog[key] = backlog

    def _dead(self, table: dict, k: Any, age: int) -> bool:
        tries, effects = table[k]
        return tries >= DEAD_MIN_TRIES and effects == 0

    def dead_probe(self, avail: set[int], grid_shape: tuple) -> Optional[tuple]:
        """Periodically re-test a dead move — the context may have changed."""
        probes: list[tuple] = []
        for aid, (tries, effects) in self.dead_simple.items():
            if aid in avail and tries >= DEAD_MIN_TRIES and effects == 0:
                probes.append(("s", aid))
        if 6 in avail:
            for (r, c), (tries, effects) in self.dead_coord.items():
                if tries >= DEAD_MIN_TRIES and effects == 0:
                    probes.append(("c", r, c))
        if not probes:
            return None
        self._dead_rotor = (self._dead_rotor + 1) % len(probes)
        return probes[self._dead_rotor]

    # -- planning --------------------------------------------------------
    def pop_untried(self, key: bytes) -> Optional[tuple]:
        lst = self.untried.get(key) or []
        if not lst:
            # progressive widening: this state's first batch is exhausted —
            # promote the next slice of backlog candidates
            backlog = self.untried_backlog.get(key)
            if backlog:
                lst = backlog[:MAX_CLICK_TARGETS]
                del backlog[:MAX_CLICK_TARGETS]
                if not backlog:
                    self.untried_backlog.pop(key, None)
                self.untried[key] = lst
        deferred: list[tuple] = []
        chosen = None
        while lst:
            asig = lst.pop(0)
            # a click target that the growing mask later swallowed is stale
            if asig[0] == "c" and self.mask[asig[1], asig[2]]:
                continue
            deaths = self.danger.get((key, asig), 0)
            if deaths >= DANGER_FATAL_AT:
                continue
            if deaths > 0:  # one death: try everything else first
                deferred.append(asig)
                continue
            chosen = asig
            break
        if chosen is None and deferred:
            chosen = deferred.pop(0)
        lst.extend(deferred)
        return chosen

    def bfs_toward_untried(self, key: bytes) -> Optional[tuple]:
        """First action of the shortest known path to a state with untried moves."""
        if key not in self.graph and key != self.start_key:
            return None
        seen = {key}
        q: deque[tuple[bytes, Optional[tuple]]] = deque([(key, None)])
        while q:
            node, first = q.popleft()
            if node != key and self.untried.get(node):
                return first
            for asig, nxt in self.graph.get(node, {}).items():
                if nxt not in seen and \
                        self.danger.get((node, asig), 0) < DANGER_FATAL_AT:
                    seen.add(nxt)
                    q.append((nxt, first if first is not None else asig))
        return None


class MyAgent(Agent):
    """Prioritized graph explorer: novelty-seeking, click-aware, death-avoiding."""

    MAX_ACTIONS = 200_000                     # effectively time-bound, not count-bound
    TIME_BUDGET_S = 8 * 3600 - 15 * 60        # soft-stop before the Kaggle wall clock

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # crc32, not hash(): hash() is process-salted -> irreproducible runs
        self._rng = random.Random(zlib.crc32(self.game_id.encode()))
        self._brain: Optional[LevelBrain] = None
        self._brains: dict[int, LevelBrain] = {}   # archive: level -> brain
        self._prev_grid: Optional[np.ndarray] = None
        self._prev_key: Optional[bytes] = None
        self._prev_asig: Optional[tuple] = None
        self._pending_data: dict = {}
        self._pending_reasoning: Optional[dict] = None
        self._explore_reset_streak = 0
        self._fail_logs = 0
        self._chain_sig: Optional[tuple] = None   # last effective click kind
        self._eff_since_probe = 0    # effective clicks since a simple action

    # -- framework hardening ---------------------------------------------
    def start_recording(self) -> None:
        # ~110 games x unbounded per-frame JSONL can fill /kaggle/working.
        pass

    def append_frame(self, frame: FrameData) -> None:
        super().append_frame(frame)
        if len(self.frames) > 10:   # keep memory bounded over an 8h run
            del self.frames[:-10]

    def _convert_raw_frame_data(self, raw: Optional[FrameDataRaw]) -> FrameData:
        # Base raises on None (e.g. transient gateway failure), which would
        # kill this game's thread for the rest of the run. A synthetic
        # NOT_PLAYED frame makes _choose emit RESET, i.e. retry.
        if raw is None:
            return FrameData(game_id=self.game_id, state=GameState.NOT_PLAYED)
        return super()._convert_raw_frame_data(raw)

    def do_action_request(self, action: GameAction) -> FrameData:
        # Never read the shared GameAction singleton's action_data — other
        # game threads clobber it between set_data and the framework's read.
        # Payloads live on this instance and go straight to step().
        data = self._pending_data
        self._pending_data = {}
        raw = self.arc_env.step(action, data=data,
                                reasoning=self._pending_reasoning)
        return self._convert_raw_frame_data(raw)

    def take_action(self, action: GameAction) -> Optional[FrameData]:
        try:
            return super().take_action(action)
        except Exception as exc:
            if self._fail_logs < 20:
                self._fail_logs += 1
                print(f"[myagent {self.game_id}] step failed "
                      f"({type(exc).__name__}: {exc}); continuing")
            self._forget_prev()
            return None

    def is_done(self, frames: list[FrameData], latest_frame: FrameData) -> bool:
        try:
            if latest_frame.state is GameState.WIN:
                return True
        except Exception:
            pass
        return (time.time() - _PROCESS_T0) >= self.TIME_BUDGET_S

    # -- main decision ---------------------------------------------------
    def choose_action(self, frames: list[FrameData],
                      latest_frame: FrameData) -> GameAction:
        try:
            return self._choose(latest_frame)
        except Exception as exc:  # never die on a weird hidden game
            if self._fail_logs < 20:
                self._fail_logs += 1
                print(f"[myagent {self.game_id}] fallback "
                      f"({type(exc).__name__}: {exc})")
            self._forget_prev()
            return self._random_fallback(latest_frame)

    def _choose(self, latest_frame: FrameData) -> GameAction:
        state = latest_frame.state

        if state is GameState.GAME_OVER:
            if self._brain is not None:
                self._brain.deaths += 1
            if self._brain and self._prev_key is not None and self._prev_asig:
                brain = self._brain
                edge = (self._prev_key, self._prev_asig)
                n = brain.danger.get(edge, 0) + 1
                brain.danger[edge] = n
                if n >= DANGER_FATAL_AT:
                    brain.graph[self._prev_key].pop(self._prev_asig, None)
                else:
                    # allow the one retry the deferral logic is built around
                    brain.untried.setdefault(self._prev_key, []).append(
                        self._prev_asig)
            self._forget_prev()
            return self._emit(GameAction.RESET, why="reset after game over")
        if state is GameState.NOT_PLAYED or latest_frame.is_empty():
            self._forget_prev()
            return self._emit(GameAction.RESET, why="initial reset")

        grid = np.asarray(latest_frame.frame[-1], dtype=np.int16)
        level = int(latest_frame.levels_completed)

        if self._brain is None or self._brain.level != level:
            if self._brain is not None and level > self._brain.level:
                print(f"[myagent {self.game_id}] level {level} reached "
                      f"at action {self.action_counter}")
            # Archive brains: a full reset that replays an earlier level gets
            # its old graph back; a fresh level inherits game-level knowledge.
            archived = self._brains.get(level)
            if archived is not None:
                self._brain = archived
            else:
                self._brain = LevelBrain(level, parent=self._brain)
                self._brains[level] = self._brain
            self._forget_prev()
        brain = self._brain
        brain.actions_here += 1

        # Learn from the transition we just observed.
        unmasked_changed = -1
        if self._prev_grid is not None:
            unmasked_changed = brain.observe_transition(self._prev_grid, grid)
            # observe_transition may have grown the mask and re-keyed the
            # graph — recompute the previous key under the current mask.
            self._prev_key = brain.state_key(self._prev_grid)

        key = brain.state_key(grid)
        is_new = key not in brain.grids
        brain.remember(key, grid)
        if brain.start_key is None:
            brain.start_key = key

        prev_worked_click = False
        if self._prev_key is not None and self._prev_asig is not None:
            brain.graph[self._prev_key][self._prev_asig] = key
            if is_new:
                brain.last_new_state_age = 0
            else:
                brain.last_new_state_age += 1
            prev_worked_click = self._update_dead(brain, unmasked_changed,
                                                  is_new)
            # click-grammar accounting: how did following the last effective
            # click kind with THIS click kind turn out?
            if self._prev_asig[0] == "c":
                b_sig = brain.click_sig_at.get(
                    (self._prev_key, self._prev_asig))
                if b_sig is not None:
                    if self._chain_sig is not None:
                        e = brain.bigram[(self._chain_sig, b_sig)]
                        e[0] += 1
                        e[1] += prev_worked_click
                    if prev_worked_click:
                        self._chain_sig = b_sig
            else:
                self._chain_sig = None
            # novelty-yield accounting per action kind
            if self._prev_asig[0] == "s":
                nk = ("s", self._prev_asig[1])
            else:
                sig = brain.click_sig_at.get((self._prev_key, self._prev_asig))
                nk = ("c", sig) if sig is not None else None
            if nk is not None:
                entry = brain.nyield[nk]
                entry[0] += 1
                entry[1] += is_new

        avail = _sanitize_avail(latest_frame.available_actions)
        brain.ensure_candidates(key, grid, avail, brain.actions_here)

        # Momentum: a simple action that just minted a NEW state often keeps
        # working (long walks, held directions) — repeat it before fanning out.
        # Deterministic while this level's deaths are few: tight action
        # budgets (a bar that GAME_OVERs on exhaustion) punish half-finished
        # runs. Once committing keeps killing us here, fan out more.
        momentum_p = 1.0 if brain.deaths < MOMENTUM_SAFE_DEATHS else 0.6
        if is_new and self._prev_asig is not None and self._prev_asig[0] == "s" \
                and self._prev_asig[1] in avail \
                and brain.danger.get((key, self._prev_asig), 0) == 0 \
                and self._rng.random() < momentum_p:
            asig = self._prev_asig
            try:
                brain.untried[key].remove(asig)
            except (KeyError, ValueError):
                pass
            self._explore_reset_streak = 0
            brain.action_use[asig[1]] += 1
            action = self._build(asig)
            self._prev_grid, self._prev_key, self._prev_asig = grid, key, asig
            return action

        # Click grammar (a click-momentum): after an effective click, follow
        # with the click kind that has effectively FOLLOWED this kind before
        # (learned bigrams — e.g. select-then-place alternation). With no
        # data yet, assume completion of the same kind (toggle-all-the-block
        # sets). Only while this state's next normal candidate is itself a
        # click: once its click quota is spent and a simple action (submit/
        # undo key) is up, the chain yields to it. Never the SAME coord we
        # just clicked: if its sig is unchanged in the new state,
        # re-clicking is a toggle-back.
        if prev_worked_click:
            self._eff_since_probe += 1
        if prev_worked_click and self._prev_key is not None:
            sig = brain.click_sig_at.get((self._prev_key, self._prev_asig))
            # same-kind candidates buried in the backlog (identical decoys
            # crowd real buttons out of the first batch) are promoted too —
            # skipping coords already proven inert
            back = brain.untried_backlog.get(key)
            if sig is not None and back:
                pulled = [a for a in back
                          if brain.click_sig_at.get((key, a)) == sig
                          and not brain._noop_coord((a[1], a[2]))]
                if pulled:
                    back = [a for a in back if a not in pulled]
                    if back:
                        brain.untried_backlog[key] = back
                    else:
                        brain.untried_backlog.pop(key, None)
                    brain.untried[key] = pulled + brain.untried.get(key, [])
            lst = brain.untried.get(key)
            # Probe: after a streak of effective clicks, give an untested
            # simple action here (submit/undo keys) one turn — "the board
            # just changed a lot" is when submit-style keys pay off.
            if lst and self._eff_since_probe >= PROBE_EVERY_EFF:
                probe = next((a for a in lst if a[0] == "s"), None)
                if probe is not None:
                    lst.remove(probe)
                    self._eff_since_probe = 0
                    self._explore_reset_streak = 0
                    brain.action_use[probe[1]] += 1
                    action = self._build(probe)
                    self._prev_grid, self._prev_key, self._prev_asig = \
                        grid, key, probe
                    return action
            if sig is not None and lst and lst[0][0] == "c":
                best, best_r = None, 0.5
                for a in lst:
                    if a == self._prev_asig or a[0] != "c" \
                            or brain.danger.get((key, a), 0) > 0:
                        continue
                    sb = brain.click_sig_at.get((key, a))
                    if sb is None:
                        continue
                    tries, worked = brain.bigram[(sig, sb)]
                    r = worked / tries if tries >= 2 else \
                        (0.75 if sb == sig else 0.0)
                    if r > best_r:
                        best, best_r = a, r
                if best is not None:
                    lst.remove(best)
                    self._explore_reset_streak = 0
                    action = self._build(best)
                    self._prev_grid, self._prev_key, self._prev_asig = \
                        grid, key, best
                    return action

        # 1) untested here; 2) periodic dead-move probe; 3) BFS toward
        # untested; 4) reset-to-start; 5) randomness.
        asig = brain.pop_untried(key)
        if asig is None and brain.actions_here % DEAD_RETRY_EVERY == 0:
            asig = brain.dead_probe(avail, grid.shape)
        if asig is None:
            asig = brain.bfs_toward_untried(key)
        if asig is None and brain.start_key is not None \
                and brain.untried.get(brain.start_key) and key != brain.start_key \
                and self._explore_reset_streak < 2:
            self._explore_reset_streak += 1
            self._forget_prev()
            return self._emit(GameAction.RESET,
                              why="reset: unexplored moves remain at level start")
        if asig is None or (brain.last_new_state_age > STUCK_RANDOM_AFTER
                            and self._rng.random() < 0.2):
            asig = self._random_asig(key, grid, avail, brain)

        self._explore_reset_streak = 0
        if asig[0] == "s":
            brain.action_use[asig[1]] += 1
            self._eff_since_probe = 0
        action = self._build(asig)
        self._prev_grid, self._prev_key, self._prev_asig = grid, key, asig
        return action

    # -- helpers ---------------------------------------------------------
    def _update_dead(self, brain: LevelBrain, unmasked_changed: int,
                     is_new: bool) -> bool:
        """Book-keep move effectiveness; return True for an effective click."""
        prev_key, asig = self._prev_key, self._prev_asig
        if unmasked_changed < 0:
            return False
        # A residual unmasked HUD tick of a cell or two is not "it worked" —
        # for simple actions either (this ended an undo/run death spiral).
        # Minting a genuinely NEW state key IS an effect, though: a submit
        # key that self-loops in wrong configurations must stay a candidate
        # so it gets one try in each new configuration.
        worked = unmasked_changed > SOFT_NOOP_CELLS or is_new
        if asig[0] == "s":
            entry = brain.dead_simple[asig[1]]
            entry[0] += 1
            entry[1] += worked
            return False
        _, r, c = asig
        for table, k in ((brain.dead_coord, (r, c)),
                         (brain.dead_click,
                          brain.click_sig_at.get((prev_key, asig)))):
            if k is not None:
                entry = table[k]
                entry[0] += 1
                entry[1] += worked
        return worked

    def _random_asig(self, key: bytes, grid: np.ndarray, avail: set[int],
                     brain: LevelBrain) -> tuple:
        simple = [a for a in avail if a != 6]
        if 6 in avail and (not simple or self._rng.random() < 0.5):
            # sample from ALL segments — the top-K may be entirely decoys
            segs = brain.segments_for(key, grid)
            if segs:
                r, c = self._rng.choice(segs)["centroid"]
            else:
                r, c = self._rng.randrange(GRID), self._rng.randrange(GRID)
            return ("c", r, c)
        if simple:
            return ("s", self._rng.choice(simple))
        return ("s", 5)

    def _emit(self, action: GameAction, data: Optional[dict] = None,
              why: str = "") -> GameAction:
        self._pending_data = data or {}
        self._pending_reasoning = {"text": why} if why else None
        return action

    def _build(self, asig: tuple) -> GameAction:
        if asig[0] == "s":
            return self._emit(GameAction.from_id(asig[1]),
                              why=f"explore simple {asig[1]}")
        _, r, c = asig
        # x is column, y is row — transposing this mirrors every click.
        return self._emit(GameAction.ACTION6,
                          data={"x": int(c), "y": int(r)},
                          why=f"click r{r} c{c}")

    def _random_fallback(self, latest_frame: FrameData) -> GameAction:
        try:
            if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
                return self._emit(GameAction.RESET, why="fallback reset")
            avail = _sanitize_avail(latest_frame.available_actions)
            aid = self._rng.choice(sorted(avail))
            if aid == 6:
                return self._emit(GameAction.ACTION6,
                                  data={"x": self._rng.randrange(GRID),
                                        "y": self._rng.randrange(GRID)},
                                  why="fallback random click")
            return self._emit(GameAction.from_id(aid), why="fallback random")
        except Exception:
            return self._emit(GameAction.RESET, why="fallback of last resort")

    def _forget_prev(self) -> None:
        self._prev_grid = self._prev_key = self._prev_asig = None
        self._chain_sig = None
