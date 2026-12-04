"""Back end: buffer insertion. One clustering routine serves three jobs:

- clock-tree synthesis: the flip-flop clock pins of each clock get a balanced tree of clock buffers;
- design-rule repair: nets driving more than `max_fanout` pins get a tree of buffers;
- hold fixing: a delay buffer goes in front of each flip-flop whose data arrives too early;
- useful skew: clock buffers in front of flip-flops that capture critical paths, so their clock
  edge comes later and borrows time from the (slacker) paths they launch.

Trees are built bottom up: sinks are split by recursive median bisection along the wider spread
until each group has at most `cap` pins, a buffer drives each group from its centroid, and the
buffers' inputs are grouped the same way until the original driver sees at most `cap` loads.
New cells are appended to the netlist and placement, then the whole design is re-legalized.
"""
from __future__ import annotations

import math

import numpy as np

from chipflow import place, sta

HOLD_MARGIN = 0.01  # ns: hold target, so routing's small arrival shifts do not tip flip-flops below zero
SKEW_UNIT = 0.025   # ns: about one CLKBUF_X1 driving a single clock pin


def _clusters(pts, idx, cap):
    if len(idx) <= cap:
        return [idx]
    p = pts[idx]
    axis = 0 if np.ptp(p[:, 0]) >= np.ptp(p[:, 1]) else 1
    o = idx[np.argsort(p[:, axis], kind="stable")]
    h = len(o) // 2
    return _clusters(pts, o[:h], cap) + _clusters(pts, o[h:], cap)


def _add_cell(net, pl, lef, name, typ, pins, cx, cy):
    m = lef["macros"][typ]
    net.cells.append((name, typ))
    net.pins.append(pins)
    pl.x = np.append(pl.x, cx - m.width / 2)
    pl.y = np.append(pl.y, cy - m.height / 2)
    pl.w = np.append(pl.w, m.width)
    pl.h = np.append(pl.h, m.height)
    pl.flip = np.append(pl.flip, False)
    return len(net.cells) - 1


def _new_net(net):
    net.n_nets += 1
    return net.n_nets - 1


def buffer_tree(net, lib, lef, pl, n, buf, cap, prefix) -> int:
    """Rebuild net n so that no net in the tree drives more than `cap` cell pins. Returns buffers added."""
    macros = lef["macros"]
    nodes = [(c, p) for c, pins in enumerate(net.pins) for p, k in pins.items()
             if k == n and lib[net.cells[c][1]].pins[p].direction != "output"]
    added = 0
    while len(nodes) > cap:
        pts = np.array([pl.pin_xy(c, p, macros, net.cells[c][1]) for c, p in nodes])
        nxt = []
        for grp in _clusters(pts, np.arange(len(nodes)), cap):
            out = _new_net(net)
            for i in grp:
                c, p = nodes[i]
                net.pins[c][p] = out
            cx, cy = pts[grp].mean(0)
            b = _add_cell(net, pl, lef, f"{prefix}{len(net.cells)}", buf, {"A": n, "Z": out}, cx, cy)
            nxt.append((b, "A"))
            added += 1
        nodes = nxt
    return added


def snapshot(net, pl):
    """Everything buffering and sizing change, so a trial can be undone exactly."""
    return (list(net.cells), [dict(p) for p in net.pins], net.n_nets,
            pl.x.copy(), pl.y.copy(), pl.w.copy(), pl.h.copy(), pl.flip.copy())


def restore(net, pl, snap):
    net.cells, net.pins, net.n_nets = list(snap[0]), [dict(p) for p in snap[1]], snap[2]
    pl.x, pl.y, pl.w, pl.h, pl.flip = (a.copy() for a in snap[3:])


def _legalize(pl, lef):
    centers = np.stack([pl.x + pl.w / 2, pl.y + pl.h / 2], 1)
    pl.x, pl.y, pl.flip = place.legalize(pl.core, lef, pl.w, pl.h, centers)


def cts(net, lib, lef, pl, cap=16, buf="CLKBUF_X3") -> dict:
    """Clock-tree synthesis: one balanced buffer tree per clock port."""
    drv, _ = net.drivers_sinks(lib)
    _, clk_nets, roots = sta.clock_network(net, lib, drv)
    added = 0
    for n in sorted(clk_nets):
        if drv.get(n, ("",))[0] == "port":
            added += buffer_tree(net, lib, lef, pl, n, buf, cap, "cts_")
    _legalize(pl, lef)
    return {"clock_ports": sorted(roots), "buffers": added, "max_fanout": cap, "cell": buf}


def repair_design(net, lib, lef, pl, period_ns, max_fanout=16, buf="BUF_X4", size_rounds=3) -> dict:
    """Buffer every cell-driven, non-clock net whose fanout exceeds max_fanout, then upsize the
    drivers of nets that still break the slew or capacitance limits (weak driver, long wire)."""
    from chipflow.size import _bigger
    macros = lef["macros"]
    t = sta.analyze(net, lib, period_ns, pl, macros, hold=False)
    before = {"slew": t["slew_violations"], "cap": t["cap_violations"]}
    drv, sinks = net.drivers_sinks(lib)
    _, clk_nets, _ = sta.clock_network(net, lib, drv)
    targets = [n for n, d in drv.items() if (d[0] != "port" or net.io) and n not in clk_nets and n not in net.const
               and sum(s[0] != "port" for s in sinks[n]) > max_fanout]
    added = sum(buffer_tree(net, lib, lef, pl, n, buf, max_fanout, "buf_") for n in targets)
    upsized = 0
    for _ in range(size_rounds):
        t = sta.analyze(net, lib, period_ns, pl, macros, hold=False)
        drv, _ = net.drivers_sinks(lib)
        cells = {drv[n][0] for n in t["slow_nets"] | t["cap_nets"] if n in drv and drv[n][0] != "port"}
        bump = [c for c in cells if _bigger(lib, net.cells[c][1])]
        if not bump:
            break
        for c in bump:
            net.cells[c] = (net.cells[c][0], _bigger(lib, net.cells[c][1]))
            pl.w[c] = macros[net.cells[c][1]].width
        upsized += len(bump)
    _legalize(pl, lef)
    t = sta.analyze(net, lib, period_ns, pl, macros, hold=False)
    return {"nets_buffered": len(targets), "buffers": added, "drivers_upsized": upsized, "max_fanout": max_fanout,
            "cell": buf, "violations_before": before, "violations_after": {"slew": t["slew_violations"], "cap": t["cap_violations"]},
            "sta": t}   # final setup timing, so the caller need not re-time


def fix_hold(net, lib, lef, pl, period_ns, buf="BUF_X1", rounds=4, setup_margin=0.05, net_len=None) -> dict:
    """Delay buffers in front of flip-flops that fail hold, where their setup slack can afford it."""
    macros = lef["macros"]
    t = sta.analyze(net, lib, period_ns, pl, macros, net_len)
    start, added = t["whs_ns"], 0
    for _ in range(rounds):
        bad = [c for c, s in t["hold_by_ff"].items() if s < HOLD_MARGIN]
        if not bad:
            break
        for c in bad:
            d = lib[net.cells[c][1]].ff["next"]
            room = t["net_slack"].get(net.pins[c][d], 0.0) - setup_margin
            # a BUF_X1 adds ~25 ps here: chain enough to cover the violation plus a 10 ps margin (routing
            # shifts arrivals a little), as far as setup room allows
            k = min(int(np.ceil((HOLD_MARGIN - t["hold_by_ff"][c]) / 0.025)), int(room / 0.035))
            for _ in range(max(0, k)):
                n_d = net.pins[c][d]
                out = _new_net(net)
                x, y = pl.pin_xy(c, d, macros, net.cells[c][1])
                _add_cell(net, pl, lef, f"hold_{len(net.cells)}", buf, {"A": n_d, "Z": out}, x, y)
                net.pins[c][d] = out
                added += 1
        _legalize(pl, lef)
        t = sta.analyze(net, lib, period_ns, pl, macros, net_len)
    return {"buffers": added, "whs_before_ns": start, "whs_after_ns": t["whs_ns"], "hold_failing": t["hold_failing"], "sta": t}



def useful_skew(net, lib, lef, pl, period_ns, rounds=8, window=0.03, max_chain=6, buf="CLKBUF_X1", net_len=None) -> dict:
    """Delay the clock of flip-flops capturing near-critical paths, by half the gap between the
    slack of the paths they capture and the paths they launch (capture gains d, launch loses d).
    Each round adds buffer chains to every flip-flop within `window` of WNS, and is kept only if
    WNS improves without new hold failures; otherwise netlist and placement are restored."""
    macros = lef["macros"]
    t = sta.analyze(net, lib, period_ns, pl, macros, net_len)
    wns0, added, kept = t["wns_ns"], 0, 0
    for _ in range(rounds):
        if t["wns_ns"] >= 0:   # met: more skew only costs clock power and hold margin
            break
        sbe, ns = t["slack_by_endpoint"], t["net_slack"]
        plan = {}
        for c, (inst, typ) in enumerate(net.cells):
            cell = lib[typ]
            sd = sbe.get(f"{inst}/{cell.ff['next']}") if cell.ff else None
            if sd is None or sd > t["wns_ns"] + window:
                continue
            # paths it launches; a self-loop is counted too though skew cannot change it (conservative)
            sq = min((ns.get(net.pins[c][p.name], math.inf) for p in cell.outputs() if p.name in net.pins[c]), default=math.inf)
            k = min(max_chain, int((sq - sd) / 2 / SKEW_UNIT))
            if k > 0:
                plan[c] = k
        if not plan:
            break
        saved = snapshot(net, pl)
        for c, k in plan.items():
            ck = lib[net.cells[c][1]].ff["clock"]
            x, y = pl.pin_xy(c, ck, macros, net.cells[c][1])
            for _ in range(k):
                out = _new_net(net)
                _add_cell(net, pl, lef, f"skew_{len(net.cells)}", buf, {"A": net.pins[c][ck], "Z": out}, x, y)
                net.pins[c][ck] = out
        _legalize(pl, lef)
        t2 = sta.analyze(net, lib, period_ns, pl, macros, net_len)
        if t2["wns_ns"] <= t["wns_ns"] + 1e-4 or t2["hold_failing"] > t["hold_failing"]:
            restore(net, pl, saved)
            break
        t, added, kept = t2, added + sum(plan.values()), kept + 1
    return {"buffers": added, "rounds_kept": kept, "wns_before_ns": wns0, "wns_after_ns": t["wns_ns"],
            "skew_ns": t["clock"]["skew_ns"], "cell": buf, "sta": t}


def _free_spot(pl, lef, w, x, y):
    """(x, y, flip) of the free row sites nearest (x, y) that fit width w, or None."""
    sw, rh = lef["site"]
    x0, y0, x1, y1 = pl.core
    ws, row_of = int(round(w / sw)), np.round((pl.y - y0) / rh).astype(int)
    best = None
    for r in range(int(round((y1 - y0) / rh))):
        dy = abs(y0 + (r + 0.5) * rh - y)
        if best and dy >= best[0]:
            continue
        idx = np.flatnonzero(row_of == r)
        s = np.round((pl.x[idx] - x0) / sw).astype(int)
        o = np.argsort(s)
        lo = np.concatenate([[0], (s + np.round(pl.w[idx] / sw).astype(int))[o]])
        hi = np.concatenate([s[o], [int(round((x1 - x0) / sw))]])
        for a, b in zip(lo, hi):
            if b - a >= ws:
                pos = min(max(int(round((x - x0) / sw - ws / 2)), a), b - ws)
                d = abs(x0 + (pos + ws / 2) * sw - x) + dy
                if best is None or d < best[0]:
                    best = (d, x0 + pos * sw, y0 + r * rh, r % 2 == 1)
    return best[1:] if best else None


def _xy(net, pl, macros, p):
    return pl.io[(p[1], p[2])] if p[0] == "port" else pl.pin_xy(p[0], p[1], macros, net.cells[p[0]][1])


def _split(net, lef, pl, par, nl, n, drv_p, sinks_n, movers, buf, near):
    """Move the sink pins `movers` of net n (driver `drv_p`, sinks `sinks_n`) behind a new `buf` on
    the free sites nearest `near`. Both halves lose their extracted parasitics and are timed on their
    bounding box times the original net's routed-length/box ratio (`par` and `nl` edited in place).
    Returns (buffer cell, new net, undo) or None when no free site fits."""
    macros = lef["macros"]
    spot = _free_spot(pl, lef, macros[buf].width, *near)
    if spot is None:
        return None
    hp = lambda ps: np.ptp([q[0] for q in ps]) + np.ptp([q[1] for q in ps])
    src = _xy(net, pl, macros, drv_p)
    ratio = nl.get(n, 0.0) / max(hp([src] + [_xy(net, pl, macros, p) for p in sinks_n]), 1e-9)
    saved, saved_par = snapshot(net, pl), (par.pop(n, None), nl.pop(n, None))
    out = _new_net(net)
    for c, p in movers:
        net.pins[c][p] = out
    b = _add_cell(net, pl, lef, f"eco_{len(net.cells)}", buf, {"A": n, "Z": out}, 0, 0)
    pl.x[b], pl.y[b], pl.flip[b] = spot
    if ratio:
        stay = [src, pl.pin_xy(b, "A", macros, buf)] + [_xy(net, pl, macros, p) for p in sinks_n if p not in movers]
        nl[n], nl[out] = ratio * hp(stay), ratio * hp([pl.pin_xy(b, "Z", macros, buf)] + [_xy(net, pl, macros, p) for p in movers])

    def undo():
        restore(net, pl, saved)
        nl.pop(out, None)                      # the rolled-back net no longer exists
        for k, v in zip((par, nl), saved_par):
            if v is not None:
                k[n] = v
    return b, out, undo


def eco_isolate(net, lib, lef, pl, period_ns, parasitics, net_len=None, margin=0.05, tries=30, buf="BUF_X1", log=None):
    """Post-route ECO, load isolation: on the worst failing nets, sinks whose own paths keep `margin`
    ns of slack move behind a new buffer in the free sites nearest the driver, so the driver sees one
    buffer pin instead of their pins and wire. Each buffer is kept only if WNS improves without hold
    getting worse below zero. Returns (report, new buffer cells); the caller reroutes and re-extracts.
    Split nets are re-estimated in `parasitics` and `net_len` (see `_split`)."""
    macros = lef["macros"]
    par, nl = parasitics, ({} if net_len is None else net_len)
    run = lambda: sta.analyze(net, lib, period_ns, pl, macros, nl, parasitics=par)
    t = run()
    start, added, tried = t["wns_ns"], [], set()
    drv, _ = net.drivers_sinks(lib)
    _, clk_nets, _ = sta.clock_network(net, lib, drv)
    while len(tried) < tries and t["wns_ns"] < 0:
        ns, sbe = t["net_slack"], t["slack_by_endpoint"]
        cand = sorted((s, n) for n, s in ns.items() if s < 0 and n not in tried and n not in clk_nets and n not in net.const)
        if not cand:
            break
        n = cand[0][1]
        tried.add(n)
        drv, sinks = net.drivers_sinks(lib)

        def spare(c, p):   # slack of the paths through sink pin p of cell c (a lower bound for gates)
            inst, typ = net.cells[c]
            if lib[typ].ff:
                return sbe.get(f"{inst}/{p}", -math.inf)
            return min((ns.get(net.pins[c][o.name], math.inf) for o in lib[typ].outputs() if o.name in net.pins[c]), default=math.inf)

        movers = [p for p in sinks[n] if p[0] != "port" and spare(*p) >= margin]
        if not movers or len(movers) == len(sinks[n]) or n not in drv:
            continue
        got = _split(net, lef, pl, par, nl, n, drv[n], sinks[n], movers, buf, _xy(net, pl, macros, drv[n]))
        if got is None:
            break
        b, _, undo = got
        t2 = run()
        if t2["wns_ns"] > t["wns_ns"] + 1e-4 and (t2["whs_ns"] or 0.0) >= min(0.0, t["whs_ns"] or 0.0):
            t = t2
            added.append(b)
            if log:
                log(f"  eco: buffered {len(movers)} of {len(sinks[n])} sinks off net {n}, extracted WNS {t['wns_ns']:+.4f} ns")
        else:
            undo()
    return {"buffers_added": len(added), "nets_tried": len(tried), "wns_before_ns": start, "wns_after_ns": t["wns_ns"]}, set(added)


def eco_hold(net, lib, lef, pl, period_ns, parasitics, net_len=None, rounds=4, setup_margin=0.02, buf="BUF_X1", log=None):
    """Post-route hold ECO: delay buffers in front of flip-flops failing hold on extracted timing, on
    the free sites nearest each D pin (no other cell moves), sized like `fix_hold` but leaving only
    `setup_margin` of setup slack. A round is kept only if WHS improves and setup gets no worse below
    zero. Returns (report, new buffer cells); the caller reroutes and re-extracts."""
    macros = lef["macros"]
    par, nl = parasitics, ({} if net_len is None else net_len)
    run = lambda: sta.analyze(net, lib, period_ns, pl, macros, nl, parasitics=par)
    t = run()
    start, added = t["whs_ns"], []
    for _ in range(rounds):
        bad = [c for c, s in t["hold_by_ff"].items() if s < HOLD_MARGIN]
        if not bad:
            break
        drv, sinks = net.drivers_sinks(lib)
        undos, new = [], []
        for c in bad:
            d = lib[net.cells[c][1]].ff["next"]
            room = t["net_slack"].get(net.pins[c][d], 0.0) - setup_margin
            for _ in range(max(0, min(int(np.ceil((HOLD_MARGIN - t["hold_by_ff"][c]) / 0.025)), int(room / 0.035)))):
                n = net.pins[c][d]
                got = _split(net, lef, pl, par, nl, n, drv[n], sinks[n], [(c, d)], buf, pl.pin_xy(c, d, macros, net.cells[c][1]))
                if got is None:
                    break
                b, out, undo = got
                drv[out], sinks[out] = (b, "Z"), [(c, d)]
                sinks[n] = [p for p in sinks[n] if p != (c, d)] + [(b, "A")]
                undos.append(undo)
                new.append(b)
        if not new:
            break
        t2 = run()
        if (t2["whs_ns"] or 0.0) > (t["whs_ns"] or 0.0) + 1e-4 and t2["wns_ns"] >= min(0.0, t["wns_ns"]) - 1e-4:
            t, added = t2, added + new
            if log:
                log(f"  eco hold: {len(new)} delay buffers, extracted WHS {t['whs_ns']:+.4f} ns")
        else:
            for u in reversed(undos):
                u()
            break
    return {"buffers_added": len(added), "whs_before_ns": start, "whs_after_ns": t["whs_ns"], "hold_failing": t["hold_failing"]}, set(added)
