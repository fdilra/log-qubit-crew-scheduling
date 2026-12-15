"""Lossless sparse set-cover reductions. All IDs in the trace refer to the input pool."""
from collections import Counter
from dataclasses import dataclass


@dataclass
class Kernel:
    paths: dict       # surviving original column id -> complete chronological path
    rows: dict        # remaining route id -> tuple of original column ids
    fixed: dict       # selected original column id -> complete path
    trace: list
    passes: int
    comparisons: int
    budget: int
    stop: str
    options: dict

    @property
    def stats(self):
        return dict(Counter(event['rule'] for event in self.trace))


def _transpose(columns, active):
    rows = {r: [] for r in active}
    for j, rs in columns.items():
        for r in rs:
            rows[r].append(j)
    for r, cover in rows.items():
        if not cover:
            raise ValueError(f'No schedule covers route {r}')
    return rows


def _duplicates(groups):
    seen = {}
    for key, items in groups.items():
        signature = frozenset(items)
        if signature in seen:
            yield key, seen[signature]
        else:
            seen[signature] = key


def reduce_set_cover(pool, *, essential=True, dominance=True, work_limit=None):
    """E/R/C with exact witnesses. A cap stops further deductions, never drops candidates.

    Only pass a complete MaximalPool. Row and column indices occupy different spaces.
    """
    if pool.mode != 'maximal':
        raise ValueError('Priority encoding requires the explicit global maximal pool')
    paths, initial = pool.incidence()
    active = dict.fromkeys(initial)
    cols = {j: tuple(p) for j, p in enumerate(paths)}
    fixed, trace = {}, []
    length = sum(map(len, paths))
    log = max(2, (length + len(active) + 1).bit_length())
    cap = 4 * (length + 1) * log**2
    if work_limit is not None:
        if work_limit < 0:
            raise ValueError('Negative work limit')
        cap = min(cap, work_limit)
    work, passes = 0, 0
    stop = 'pass_limit'

    def log_drop(rule, removed, witness=None):
        trace.append(dict(rule=rule, removed=removed, witness=witness, step=passes))

    def search(groups, reverse, drop_superset):
        """Only possible supersets containing the rarest element need inspection."""
        nonlocal work
        sets = {j: set(items) for j, items in groups.items()}
        removed = set()
        for a, items in groups.items():
            if a in removed:
                continue
            pivot = min(items, key=lambda x: len(reverse[x]))
            for b in reverse[pivot]:
                # Charge even skipped candidates. Charge a full scan for each subset test.
                cost = len(items) + 1
                if work + cost > cap:
                    return removed, True
                work += cost
                if b in removed or len(items) >= len(sets[b]):
                    continue
                if sets[a].issubset(sets[b]):
                    if drop_superset:
                        removed.add(b)
                        log_drop('implied_row', b, a)
                    else:
                        removed.add(a)
                        log_drop('dominated_column', a, b)
                        break
        return removed, False

    def restrict():
        out = {}
        for j, items in cols.items():
            if j in fixed:
                continue
            rest = tuple(r for r in items if r in active)
            if rest:
                out[j] = rest
            else:
                log_drop('empty_column', j)
        return out

    for passes in range(1, 2 * log + 1):
        changed = len(trace)
        rows = _transpose(cols, active)
        if essential:
            for r, ids in rows.items():
                if r in active and len(ids) == 1:
                    j = ids[0]
                    fixed[j] = paths[j]
                    trace.append(dict(rule='fixed', column=j, route=r, step=passes))
                    for route in cols[j]:
                        active.pop(route, None)
            if len(trace) != changed:
                cols = restrict()
                if not active:
                    stop = 'solved'
                    break
                rows = _transpose(cols, active)
        # Equal cover sets and equal projected paths are interchangeable.
        for r, keep in _duplicates(rows):
            active.pop(r)
            log_drop('duplicate_row', r, keep)
        cols = restrict()
        for j, keep in list(_duplicates(cols)):
            del cols[j]
            log_drop('duplicate_column', j, keep)
        if dominance and cols:
            rows = _transpose(cols, active)
            gone, exhausted = search(rows, cols, True)
            for r in gone:
                del active[r]
            if gone:
                cols = restrict()
                rows = _transpose(cols, active)
            if not exhausted:
                gone, exhausted = search(cols, rows, False)
                for j in gone:
                    del cols[j]
            if exhausted:
                stop = 'work_limit'
                break
        if changed == len(trace):
            stop = 'fixed_point'
            break
    rows = _transpose(cols, active)
    return Kernel({j: paths[j] for j in cols}, {r: tuple(v) for r, v in rows.items()},
                  fixed, trace, passes, work, cap, stop,
                  dict(essential=essential, dominance=dominance))
