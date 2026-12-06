"""chipflow: Verilog to placed-and-routed layout on Nangate45.

  python -m chipflow fetch-pdk
  python -m chipflow flow --design systolic --param N=4 --clock-ns 2.0 --out runs/sa4
  python -m chipflow flow --verilog my.v --top my_top --clock-ns 1.5 --out runs/my
  python -m chipflow flow --design systolic --sdc designs/systolic_array.sdc --out runs/sa4_sdc
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from chipflow import buffer, designs, detail, layout, pdk, place, power, route, sdc, sim, size, sta, synth


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _summary(t):
    return {k: v for k, v in t.items() if k not in ("critical_path", "slack_by_endpoint", "net_slack", "hold_by_ff", "slow_nets", "cap_nets")}


def flow(a):
    """Run every stage; returns (report, internals) so tools like demo/build_data.py can reuse them."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = print
    t0 = time.time()
    pdk.fetch()
    L = pdk.load_liberty()
    lib, lef = L["cells"], pdk.load_lef()
    if a.design:
        spec = designs.DESIGNS[a.design]
        sources, top = spec["sources"], spec["top"]
        params = dict(spec["params"])
    else:
        sources, top, params, spec = a.verilog, a.top, {}, None
    for kv in a.param or []:
        k, v = kv.split("=")
        params[k] = int(v)
    retime = a.retime if a.retime is not None else bool(spec and spec.get("retime"))
    rep = {"design": top, "params": params, "retime": retime}

    log(f"[1/8] synthesis: {top} {params}")
    net, rep["synth"] = synth.synthesize(sources, top, params, out, retime=retime)
    if a.sdc:   # constraints file; its create_clock sets the period unless --clock-ns is given
        net.io, period = sdc.read(a.sdc, net, lib)
        a.clock_ns = a.clock_ns or period or 2.0
        rep["io"] = {"sdc": Path(a.sdc).name} | sdc.summary(net.io)
    else:
        a.clock_ns = a.clock_ns or 2.0
        if a.io:  # default budget: the world outside the block uses io_budget of the cycle on each side
            d = a.io_budget * a.clock_ns
            net.io = sdc.budget(net, d, a.input_driver, a.output_load)
            rep["io"] = {"input_delay": d, "output_delay": d, "driver": a.input_driver, "output_load": a.output_load}
    rep["clock_ns"] = a.clock_ns
    log(f"      {rep['synth']['cells']} cells, {rep['synth']['area_um2']:.0f} um2, {rep['synth']['flip_flops']} flip-flops, "
        f"{len(rep['synth']['lint_warnings'])} lint warnings")

    def simulate(tag):
        s = sim.Simulator(net, lib)
        rng = np.random.default_rng(a.seed)
        if spec and spec.get("tb"):
            res = spec["tb"](s, params, rng)
            log(f"      {tag}: {res['mismatches']} mismatches in {res['checked']} checked outputs vs golden model")
        else:
            for _ in range(32):
                s.step({p: rng.integers(0, 2 ** 63, size=len(ns), dtype=np.uint64)
                        for p, (d, ns) in net.ports.items() if d == "input"})
            res = {"checked": 0, "mismatches": None, "cycles": s.cycles, "note": "random stimulus, activity only"}
            log(f"      {tag}: no golden model, random stimulus for switching activity only")
        return res, s

    log("[2/8] gate-level simulation")
    rep["verify"], s = simulate("synthesized netlist")

    log("[3/8] floorplan + global placement + legalization")
    pl = place.place(net, lib, lef, util=a.util, seed=a.seed, log=log, device=a.device)
    rep["place"] = {k: v for k, v in pl.stats.items() if k != "gp_hist"}
    log(f"      core {pl.stats['core_um']} um, HPWL {pl.stats['hpwl_um']:.0f} um, legalization moved {pl.stats['legal_disp_avg_um']} um avg")
    t_pl = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], hold=False)
    weights = None
    if a.timing_driven:  # weight near-critical nets, re-place from the current solution
        weights = place.timing_weights(t_pl, a.clock_ns)
        log(f"      fmax {t_pl['fmax_mhz']} MHz; timing-driven re-placement weighting {len(weights)} nets")
        pl = place.place(net, lib, lef, util=a.util, seed=a.seed, init=np.stack([pl.x + pl.w / 2, pl.y + pl.h / 2], 1), net_weight=weights,
                         device=a.device)
        rep["place"] = {k: v for k, v in pl.stats.items() if k != "gp_hist"} | {"timing_driven_nets": len(weights)}

    log("[4/8] clock tree, design-rule repair, timing repair, hold")
    if a.cts:
        rep["cts"] = buffer.cts(net, lib, lef, pl)
        log(f"      clock tree: {rep['cts']['buffers']} {rep['cts']['cell']} buffers")
    if a.buffer:
        rep["repair"] = buffer.repair_design(net, lib, lef, pl, a.clock_ns)
        log(f"      design-rule repair: {rep['repair']['nets_buffered']} nets buffered ({rep['repair']['buffers']} buffers), "
            f"{rep['repair']['drivers_upsized']} drivers upsized; slew/cap violations "
            f"{rep['repair']['violations_before']['slew']}/{rep['repair']['violations_before']['cap']} -> "
            f"{rep['repair']['violations_after']['slew']}/{rep['repair']['violations_after']['cap']}")
    t_pl = rep["repair"].pop("sta") if a.buffer else sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], hold=False)
    def finish(pl, r):
        """Everything after setup repair: hold, routing (with congestion re-placement), post-route
        repair, timing and power. Fills r; returns (placement, route, routed timing)."""
        if a.cts:
            r["hold_fix"] = buffer.fix_hold(net, lib, lef, pl, a.clock_ns)
            log(f"      hold: worst slack {r['hold_fix']['whs_after_ns']:+.3f} ns, {r['hold_fix']['buffers']} delay buffers")
        t_pl = r["hold_fix"].pop("sta") if a.cts else sta.analyze(net, lib, a.clock_ns, pl, lef["macros"])
        r["sta_placed"] = _summary(t_pl)
        log(f"      WNS {t_pl['wns_ns']:+.3f} ns, fmax {t_pl['fmax_mhz']} MHz, skew {t_pl['clock']['skew_ns']} ns")
        r["verify_backend"], s = simulate("re-verified after clock tree, buffering and sizing")

        log("[5/8] global routing")
        rt = route.route(net, lib, pl, lef, log=log)
        rounds = 0
        while rt["overflow"] and rounds < a.routability_rounds:  # inflate congested cells, re-place, reroute
            rounds += 1
            f = route.inflation(pl, rt["grid_obj"])
            log(f"      overflow {rt['overflow']}: routability round {rounds}, inflating {int((f > 1).sum())} cells and re-placing")
            pl = place.place(net, lib, lef, util=a.util, seed=a.seed, device=a.device, init=np.stack([pl.x + pl.w / 2, pl.y + pl.h / 2], 1),
                             inflate=f, net_weight=weights)
            rt = route.route(net, lib, pl, lef)
        if rounds:
            r["place"] = {k: v for k, v in pl.stats.items() if k != "gp_hist"} | {
                k: r["place"][k] for k in ("timing_driven_nets",) if k in r["place"]}
            r["sta_placed"] = _summary(sta.analyze(net, lib, a.clock_ns, pl, lef["macros"]))
        r["route"] = {k: v for k, v in rt.items() if k not in ("net_len", "grid_obj", "conns")} | {"routability_rounds": rounds}
        log(f"      wirelength {rt['wirelength_um']:.0f} um, overflow {rt['overflow']}, peak edge use {rt['max_util']:.2f}")

        log("[6/8] timing after routing")
        t_rt = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], rt["net_len"])
        if a.size and t_rt["wns_ns"] < 0:  # post-route repair on routed lengths, then reroute the moved cells
            r["sizing_post_route"] = size.upsize(net, lib, lef, pl, a.clock_ns, log=log, net_len=rt["net_len"])
            r["sizing_post_route"].pop("sta")
            rt = route.route(net, lib, pl, lef)
            r["route"] |= {k: v for k, v in rt.items() if k not in ("net_len", "grid_obj", "conns")}
            t_rt = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], rt["net_len"])
            log(f"      post-route sizing: {r['sizing_post_route']['cells_upsized']} cells, rerouted overflow {rt['overflow']}")
        if a.cts and t_rt["hold_failing"]:  # post-route hold repair on routed lengths, then reroute
            r["hold_fix_post_route"] = buffer.fix_hold(net, lib, lef, pl, a.clock_ns, net_len=rt["net_len"])
            r["hold_fix_post_route"].pop("sta")
            rt = route.route(net, lib, pl, lef)
            r["route"] |= {k: v for k, v in rt.items() if k not in ("net_len", "grid_obj", "conns")}
            t_rt = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], rt["net_len"])
            log(f"      post-route hold fix: {r['hold_fix_post_route']['buffers']} delay buffers, rerouted overflow {rt['overflow']}")
        r["sta_routed"] = _summary(t_rt)
        r["critical_path"] = [{k: v for k, v in st.items() if k != "idx"} for st in t_rt["critical_path"]]
        log(f"      setup WNS {t_rt['wns_ns']:+.3f} ns, TNS {t_rt['tns_ns']} ns, fmax {t_rt['fmax_mhz']} MHz, {len(t_rt['critical_path'])} stages; "
            f"hold WHS {t_rt['whs_ns']:+.3f} ns ({t_rt['hold_failing']} failing); clock skew {t_rt['clock']['skew_ns']} ns")

        log("[7/8] power")
        r["power"] = power.analyze(net, lib, L["voltage"], a.clock_ns, s.toggles, s.cycles, 64, rt["net_len"])
        log(f"      {r['power']['total_mw']} mW (clock {r['power']['clock_mw']} mW)")

        return pl, rt, t_rt

    skew = a.useful_skew and a.cts
    done = None
    if (a.size or skew) and t_pl["wns_ns"] < 0:   # setup repair: try sizing vs. useful skew + sizing, keep the better
        finished = {}

        def judge(name):   # run the rest of the flow on this candidate, keep the result, put the netlist back
            log(f"      -- lookahead: {name} --")
            snap, r = buffer.snapshot(net, pl), {"place": dict(rep["place"])}
            pl2, rt2, t2 = finish(pl, r)
            finished[name] = (buffer.snapshot(net, pl2), pl2, rt2, t2, r)
            score = {"wns_ns": t2["wns_ns"], "power_mw": r["power"]["total_mw"],
                     "area_um2": round(sum(lib[t].area for _, t in net.cells), 1), "judged_on": "full back end"}
            buffer.restore(net, pl, snap)    # the finished netlist is scored above, before this
            return score
        rr, t_pl = size.close_setup(net, lib, lef, pl, a.clock_ns, judge, skew=skew, sizing=a.size, log=log)
        rep["timing_repair"] = {k: rr.pop(k) for k in ("chosen", "candidates")}
        rep |= rr   # the chosen strategy's "useful_skew" / "sizing" reports
        log(f"      setup repair: kept {rep['timing_repair']['chosen']}")
        done = finished.get(rep["timing_repair"]["chosen"])
    if done:   # the chosen candidate already ran the rest of the flow: adopt its finished state
        snap, pl, rt, t_rt, r = done
        buffer.restore(net, pl, snap)
        rep |= r
        area = sum(lib[t].area for _, t in net.cells)
        assert round(area, 1) == rep["timing_repair"]["candidates"][rep["timing_repair"]["chosen"]]["area_um2"]
    else:
        pl, rt, t_rt = finish(pl, rep)

    wires = None
    if a.detail:   # track assignment + detailed routing on the metal tracks (not timed: global lengths are)
        log("      track assignment + detailed routing")
        det = detail.route(net, lib, pl, lef, rt, log=log)
        rep["detail"] = {k: v for k, v in det.items() if k not in ("sol", "pins", "pin_of", "grid")}
        wires = detail.def_wires(det)
        log(f"      detailed: {det['nets']} nets, {det['shorts']} shorts, {det['opens']} opens, {det['off_track']} off-track, "
            f"{det['via_spacing']} cut-spacing, {det['pin_off_shape']} pins off-shape; "
            f"{sum(det['wirelength_um'].values()):.0f} um, {sum(det['vias'].values())} vias")
        par = detail.extract(det, net, lib, lef)
        t_det = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], rt["net_len"], parasitics=par)
        need_setup, need_hold = a.size and t_det["wns_ns"] < 0, a.cts and (t_det["whs_ns"] or 0.0) < 0
        if need_setup or need_hold:   # ECO on extracted timing: resize, isolate loads, then hold buffers; reroute only the touched nets
            eco, cells = {"cells_resized": 0, "cells_pushed": 0, "wns_before_ns": t_det["wns_ns"], "whs_before_ns": t_det["whs_ns"]}, set()
            if need_setup:
                r, cells = size.eco_resize(net, lib, lef, pl, a.clock_ns, par, rt["net_len"], log=log)
                eco |= r
                if r["wns_after_ns"] < 0:
                    iso, bufs = buffer.eco_isolate(net, lib, lef, pl, a.clock_ns, par, rt["net_len"], log=log)
                    eco, cells = eco | {k: v for k, v in iso.items() if k != "wns_before_ns"}, cells | bufs
            if a.cts:   # last: the setup moves are not checked against hold
                h, bufs = buffer.eco_hold(net, lib, lef, pl, a.clock_ns, par, rt["net_len"], log=log)
                eco, cells = eco | {"hold_buffers": h["buffers_added"]}, cells | bufs
            touched = {n for c in cells for n in net.pins[c].values() if n not in net.const}
            if cells:
                det = detail.route(net, lib, pl, lef, rt, base=det, changed_nets=touched)
                wires = detail.def_wires(det)
                rep["detail"] = {k: v for k, v in det.items() if k not in ("sol", "pins", "pin_of", "grid")}
                par = detail.extract(det, net, lib, lef)
                t_det = sta.analyze(net, lib, a.clock_ns, pl, lef["macros"], rt["net_len"], parasitics=par)
            rep["eco"] = eco | {"nets_rerouted": len(touched), "wns_reextracted_ns": t_det["wns_ns"], "whs_reextracted_ns": t_det["whs_ns"],
                                "shorts": det["shorts"], "opens": det["opens"], "via_spacing": det["via_spacing"]}
            log(f"      ECO: {eco['cells_resized']} cells upsized ({eco['cells_pushed']} neighbours pushed), "
                f"{eco.get('buffers_added', 0)} isolation buffers, {eco.get('hold_buffers', 0)} hold buffers, {len(touched)} nets rerouted; "
                f"extracted WNS {eco['wns_before_ns']:+.3f} -> {t_det['wns_ns']:+.3f} ns, WHS {eco['whs_before_ns'] or 0:+.3f} -> "
                f"{t_det['whs_ns'] or 0:+.3f} ns; {det['shorts']} shorts, {det['opens']} opens")
            rep["verify_eco"], _ = simulate("re-verified after the ECO")
        rep["sta_detailed"] = _summary(t_det)
        log(f"      timing on extracted wires: WNS {t_det['wns_ns']:+.3f} ns, fmax {t_det['fmax_mhz']} MHz, WHS {t_det['whs_ns']:+.3f} ns "
            f"(global wire model: fmax {t_rt['fmax_mhz']} MHz; coupling {detail.extract.coupling_fF:.0f} fF of the extracted C)")

    log("[8/8] outputs")
    layout.write_def(out / "placed.def", net, pl, lef, wires, lib)
    layout.write_svg(out / "layout.svg", net, pl, lib, [st["idx"] for st in t_rt["critical_path"] if "idx" in st])
    layout.write_congestion_svg(out / "congestion.svg", rt["grid_obj"])
    rep["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(_clean(rep), indent=1))
    log(f"      {out}/report.json, layout.svg, congestion.svg, placed.def, netlist.v  ({rep['seconds']} s)")
    return rep, {"net": net, "lib": lib, "lef": lef, "pl": pl, "route": rt, "sta": t_rt, "params": params,
                 "sources": sources}


def main(argv=None):
    p = argparse.ArgumentParser("chipflow")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-pdk")
    f = sub.add_parser("flow")
    src = f.add_mutually_exclusive_group(required=True)
    src.add_argument("--design", choices=sorted(designs.DESIGNS))
    src.add_argument("--verilog", nargs="+")
    f.add_argument("--top")
    f.add_argument("--param", action="append", help="NAME=INT parameter override")
    f.add_argument("--clock-ns", type=float, default=None, help="clock period (default: the SDC's create_clock, else 2.0)")
    f.add_argument("--sdc", help="timing constraints file (replaces --io-budget/--input-driver/--output-load)")
    f.add_argument("--util", type=float, default=0.6)
    f.add_argument("--routability-rounds", type=int, default=2, help="re-place congested regions up to N times")
    f.add_argument("--timing-driven", action=argparse.BooleanOptionalAction, default=True, help="re-place with critical nets weighted")
    f.add_argument("--size", action=argparse.BooleanOptionalAction, default=True, help="upsize cells when timing fails")
    f.add_argument("--cts", action=argparse.BooleanOptionalAction, default=True, help="build a clock tree, check and fix hold")
    f.add_argument("--device", default="cpu", help="torch device for global placement (cuda on a GPU machine; untested here)")
    f.add_argument("--detail", action=argparse.BooleanOptionalAction, default=False,
                   help="track assignment + detailed routing on metal2-6, wires in the DEF (about 4x the flow's runtime)")
    f.add_argument("--useful-skew", action=argparse.BooleanOptionalAction, default=True,
                   help="when setup fails, delay capture clocks of critical flip-flops (before sizing)")
    f.add_argument("--retime", action=argparse.BooleanOptionalAction, default=None,
                   help="retime flip-flops in synthesis (more flip-flops and area; outputs may lose their registers "
                        "unless registered at the edge). Default: on for the systolic array, off otherwise")
    f.add_argument("--io", action=argparse.BooleanOptionalAction, default=True, help="time ports with I/O constraints")
    f.add_argument("--io-budget", type=float, default=0.3, help="input and output delay as a fraction of the clock period")
    f.add_argument("--input-driver", default="BUF_X4", help="library cell assumed to drive each input port")
    f.add_argument("--output-load", type=float, default=4.0, help="load on each output port, fF")
    f.add_argument("--buffer", action=argparse.BooleanOptionalAction, default=True, help="buffer high-fanout nets, fix slew/cap limits")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", default="runs/latest")
    a = p.parse_args(argv)
    if a.cmd == "fetch-pdk":
        print(pdk.fetch())
    else:
        if a.verilog and not a.top:
            p.error("--verilog needs --top")
        flow(a)  # returns (report, internals); the CLI only needs the files it writes


if __name__ == "__main__":
    main()
