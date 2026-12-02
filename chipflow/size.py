"""Back end, timing repair: gate sizing with the library's drive strengths (X1 -> X2 -> X4 ...).

Greedy, slack-driven: each round upsizes the worst-slack cells one step, in a batch. A batch is
kept only if WNS improves; otherwise it is undone and a smaller batch is tried, because a bigger
gate also loads its own driver harder. Wider cells are re-legalized afterwards.
"""
from __future__ import annotations

import re

import numpy as np

from chipflow import place, sta


def _bigger(lib, typ):
    m = re.fullmatch(r"(.+)_X(\d+)", typ)
    if not m:
        return None
    sizes = sorted(int(re.fullmatch(r".+_X(\d+)", t).group(1)) for t in lib if re.fullmatch(re.escape(m.group(1)) + r"_X\d+", t))
    up = [s for s in sizes if s > int(m.group(2))]
    return f"{m.group(1)}_X{up[0]}" if up else None


def upsize(net, lib, lef, pl, period_ns, max_rounds=40, log=None, net_len=None) -> dict:
    """net_len: routed lengths for post-route sizing (else placed HPWL estimates)."""
    macros = lef["macros"]
    area = lambda: float(sum(lib[t].area for _, t in net.cells))
    t = sta.analyze(net, lib, period_ns, pl, macros, net_len, hold=False)
    start = {"wns_ns": t["wns_ns"], "area_um2": round(area(), 1)}
    changed, batch_frac, rounds = set(), 0.25, 0
    while rounds < max_rounds and t["wns_ns"] < 0:
        rounds += 1
        ns = t["net_slack"]
        crit = []
        for c, (inst, typ) in enumerate(net.cells):
            outs = [net.pins[c][p.name] for p in lib[typ].outputs() if p.name in net.pins[c]]
            s = min((ns.get(n, np.inf) for n in outs), default=np.inf)
            if s < 0 and _bigger(lib, typ):
                crit.append((s, c))
        if not crit:
            break
        crit.sort()
        batch = [c for _, c in crit[:max(1, int(len(crit) * batch_frac))]]
        old = {c: net.cells[c] for c in batch}
        for c in batch:
            inst, typ = net.cells[c]
            net.cells[c] = (inst, _bigger(lib, typ))
            pl.w[c] = macros[net.cells[c][1]].width
        t2 = sta.analyze(net, lib, period_ns, pl, macros, net_len, hold=False)
        if t2["wns_ns"] > t["wns_ns"] + 1e-4:
            t = t2
            changed.update(batch)
            if log:
                log(f"  size round {rounds:2d}: upsized {len(batch):4d} cells, WNS {t['wns_ns']:+.4f} ns")
        else:
            for c, v in old.items():
                net.cells[c] = v
                pl.w[c] = macros[v[1]].width
            if len(batch) == 1:
                break
            batch_frac /= 2
    centers = np.stack([pl.x + pl.w / 2, pl.y + pl.h / 2], 1)
    pl.x, pl.y, pl.flip = place.legalize(pl.core, lef, pl.w, pl.h, centers)
    final = sta.analyze(net, lib, period_ns, pl, macros, net_len, hold=False)
    return {"rounds": rounds, "cells_upsized": len(changed), "wns_before_ns": start["wns_ns"],
            "wns_after_ns": final["wns_ns"], "area_before_um2": start["area_um2"], "area_after_um2": round(area(), 1),
            "sta": final}


def close_setup(net, lib, lef, pl, period_ns, judge, skew=True, sizing=True, log=None) -> tuple[dict, dict]:
    """Setup repair that picks its strategy by outcome. Gate sizing alone, and useful skew followed
    by sizing, each run from the same state. When both are possible, judge(name) scores each one
    (the flow passes the rest of the back end: hold repair, routing with congestion re-placement,
    post-route repair, power) and must leave the netlist as it found it. The better final WNS wins;
    when both meet timing, the lower power, then area. Returns (report, setup timing at placed
    lengths of the chosen strategy)."""
    from chipflow import buffer
    start, runs = buffer.snapshot(net, pl), {}
    plans = ([("sizing", False)] if sizing else []) + ([("useful_skew+sizing" if sizing else "useful_skew", True)] if skew else [])
    for name, use_skew in plans:
        buffer.restore(net, pl, start)
        r, t = {}, None
        if use_skew:
            r["useful_skew"] = buffer.useful_skew(net, lib, lef, pl, period_ns)
            t = r["useful_skew"].pop("sta")
        if sizing and (t is None or t["wns_ns"] < 0):
            r["sizing"] = upsize(net, lib, lef, pl, period_ns, log=log)
            t = r["sizing"].pop("sta")
        r["outcome"] = judge(name) if len(plans) > 1 else {"wns_ns": t["wns_ns"], "power_mw": 0.0, "area_um2": 0.0}
        runs[name] = (r, t, buffer.snapshot(net, pl))
    out = lambda k: runs[k][0]["outcome"]
    pick = max(runs, key=lambda k: (min(out(k)["wns_ns"], 0.0), -out(k)["power_mw"], -out(k)["area_um2"]))
    r, t, state = runs[pick]
    buffer.restore(net, pl, state)
    return {"chosen": pick, "candidates": {k: out(k) for k in runs}} | {k: v for k, v in r.items() if k != "outcome"}, t


def _room(pl, sw, c, w2, limit):
    """{cell: new x} that fits cell c at width w2 in its row, pushing at most `limit` neighbours
    (fewest pushed, then least motion), or None. Works in site units of width sw."""
    x0, end = pl.core[0], int(round((pl.core[2] - pl.core[0]) / sw))
    row = sorted(np.flatnonzero(np.isclose(pl.y, pl.y[c])), key=lambda k: pl.x[k])
    s = {k: int(round((pl.x[k] - x0) / sw)) for k in row}
    wd = {k: int(round(pl.w[k] / sw)) for k in row}
    i, w2s = row.index(c), int(round(w2 / sw))
    best = None
    for dl in range(w2s - wd[c] + 1):          # dl sites to the left, the rest to the right
        new, e = {c: s[c] - dl}, s[c] - dl + w2s
        for k in row[i + 1:]:
            if s[k] >= e:
                break
            new[k], e = e, e + wd[k]
        b = new[c]
        for k in reversed(row[:i]):
            if s[k] + wd[k] <= b:
                break
            new[k] = b = b - wd[k]
        cost = (len(new) - 1, sum(abs(v - s[k]) for k, v in new.items()))
        if e <= end and b >= 0 and cost[0] <= limit and (best is None or cost < best[0]):
            best = (cost, new)
    return {k: x0 + v * sw for k, v in best[1].items()} if best else None


def eco_resize(net, lib, lef, pl, period_ns, parasitics, net_len=None, max_rounds=20, max_push=4, log=None) -> tuple[dict, set]:
    """ECO timing repair after detailed routing: upsize cells on negative-slack nets using timing on
    the extracted wires. A first pass grows cells only into their own row gap; if setup still fails,
    a second pass may push up to `max_push` row neighbours aside (see `_room`). Batches are kept
    only if WNS improves. Returns (report, resized and pushed cells); the caller
    reroutes the nets on those cells and re-extracts.
    shortcut: the extracted delays keep the old pin capacitances and positions until that re-extraction."""
    macros = lef["macros"]
    run = lambda: sta.analyze(net, lib, period_ns, pl, macros, net_len, hold=False, parasitics=parasitics)
    t = run()
    start = t["wns_ns"]
    resized, pushed = set(), set()
    blocked = {"max_size": set(), "no_room": set()}  # why critical cells could not grow
    # in place first: pushing disturbs more wires, so it only gets what in-place growth left failing
    for limit in sorted({0, max_push}):
        batch_frac = 0.25
        for _ in range(max_rounds):
            if t["wns_ns"] >= 0:
                break
            ns = t["net_slack"]
            crit = []
            for c, (_, typ) in enumerate(net.cells):
                outs = [net.pins[c][p.name] for p in lib[typ].outputs() if p.name in net.pins[c]]
                s_ = min((ns.get(n, np.inf) for n in outs), default=np.inf)
                if s_ < 0:
                    if _bigger(lib, typ):
                        crit.append((s_, c))
                    else:
                        blocked["max_size"].add(c)
            crit.sort()
            batch, old = [], {}
            for _, c in crit[:max(1, int(len(crit) * batch_frac))]:
                typ2 = _bigger(lib, net.cells[c][1])
                moves = _room(pl, lef["site"][0], c, macros[typ2].width, limit)
                if moves is None:
                    blocked["no_room"].add(c)
                    continue
                for k, x in moves.items():
                    old.setdefault(k, (net.cells[k], pl.x[k], pl.w[k]))
                    pl.x[k] = x
                net.cells[c] = (net.cells[c][0], typ2)
                pl.w[c] = macros[typ2].width
                batch.append(c)
            if not batch:
                break
            t2 = run()
            if t2["wns_ns"] > t["wns_ns"] + 1e-4:
                t = t2
                resized.update(batch)
                pushed.update(old)
                if log:
                    log(f"  eco round: upsized {len(batch)} cells ({len(old) - len(batch)} pushed), extracted WNS {t['wns_ns']:+.4f} ns")
            else:
                for c, (cell, x, w) in old.items():
                    net.cells[c] = cell
                    pl.x[c], pl.w[c] = x, w
                if len(batch) == 1:
                    break
                batch_frac /= 2
    return {"cells_resized": len(resized), "cells_pushed": len(pushed - resized), "wns_before_ns": start, "wns_after_ns": t["wns_ns"],
            "blocked_max_size": len(blocked["max_size"] - resized), "blocked_no_room": len(blocked["no_room"] - resized)}, pushed
