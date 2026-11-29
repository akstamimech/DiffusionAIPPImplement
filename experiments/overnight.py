"""
Overnight experiment queue: tuning on validation maps, then the main comparisons on held-out maps.

    python experiments/overnight.py --dry-run            # job counts and rough durations only
    python experiments/overnight.py --smoke              # tiny version of everything (2 + 2 maps, 20 s missions), results/smoke
    python experiments/overnight.py                      # the real thing, results/overnight

Stages (every flight is one subprocess, one math thread, pinned to one core, so planners never share a core):
  A  tuning on the validation maps   CMA-ES iterations, diffusion DDIM noise, MDN selection rule, execution chunk, diffusion checkpoint
  B  main comparison, paced          held-out maps, 150 s wall clock, all planners (claims i, ii)
  C  equal-step comparison           same planners, no wall-clock limit and no step padding (plan quality without latency)
  D  four-corner map, paced          NAIP-format synthetic map 200: important = low NDVI in the four corners, start in the centre
  E  analysis                        analysis/summarize_overnight.py and analysis/state_shift_check.py

Settings chosen on the validation maps (stage A) are written to <results>/chosen_settings.json and used by B, C and D.
Everything resumes: a flight whose summary file exists is skipped, so the script can simply be started again.
Progress: <results>/status.json (counts per stage) and <results>/overnight.log.
"""
import argparse
import ctypes
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

_trapz = getattr(np, "trapezoid", None) or np.trapz
ROOT = Path(__file__).resolve().parents[1]
VAL = [27, 28, 29, 30, 33, 34, 35, 37, 38, 39]
TEST = [41, 43, 45, 47, 48, 50, 51, 52, 55, 56, 59, 63]
CORNER_MAP = 200
SEEDS = [1, 2, 3]
SCRIPT = {k: f"planners/{k}/run.py" for k in ("lawnmower", "realgreedy", "cmaes", "imitatetrans", "mdn", "diffusion")}
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
CKPT_1550 = ROOT / "planners" / "diffusion" / "checkpoints" / "new_1550.pth"
DEFAULTS = {"cmaes_iters": 10, "cmaes_chunk": 40, "imitate_chunk": 20, "mdn_select": "sample", "mdn_chunk": 20,
            "diffusion_eta": 0.0, "diffusion_chunk": 20, "diffusion_ckpt": "1200"}


class Log:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf8") as fh:
            fh.write(line + "\n")


def job(stage, label, planner, map_id, seed, env=None, expect=150.0):
    return dict(stage=stage, label=label, planner=planner, map=map_id, seed=seed, env=dict(env or {}), expect=expect,
                tag=f"{label}_m{map_id}_s{seed}")


def out_dir(results, j):
    hits = list((results / j["stage"]).glob(f"*_map_NAIP_{j['map']}_viz_{j['tag']}"))
    return hits[0] if hits else None


def done(results, j):
    d = out_dir(results, j)
    summary = d / f"map_{j['map']}_summary.json" if d is not None else None
    if summary is None or not summary.exists():
        return False
    try:
        s = json.loads(summary.read_text())
        if s.get("wallclock_seconds", 0) > 0 and s["flight_seconds"] > 1.5 * s["wallclock_seconds"] + 120:
            d.rename(d.with_name(d.name + "_INVALID"))             # the machine slept mid-flight: the timing is meaningless, run it again
            return False
    except Exception:
        return False
    return True


def run_job(results, j, core, args):
    env = {**os.environ, **ONE_THREAD, "PYTHONIOENCODING": "utf-8", "SKIP_VIZ": "1", "SELECTED_MAP": str(j["map"]),
           "SENSORNOISE_SEED": str(100 + j["seed"]), "RUN_SEED": str(j["seed"]), "CMA_SEED": str(55 + j["seed"]),
           "RESULTS_ROOT": str(results / j["stage"]), "RUN_OUTPUT_TAG": j["tag"]}
    env.update({k: str(v) for k, v in j["env"].items()})
    log_dir = results / j["stage"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_dir / f"{j['tag']}.log", "w", encoding="utf8") as fh:
        proc = subprocess.Popen([sys.executable, "-u", SCRIPT[j["planner"]]], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        try:
            psutil.Process(proc.pid).cpu_affinity([core])
        except Exception as exc:                                  # pinning is best effort
            fh.write(f"\n[orchestrator] could not pin to core {core}: {exc}\n")
        try:
            proc.wait(timeout=max(3 * j["expect"], 900) if not args.smoke else 900)
        except subprocess.TimeoutExpired:
            proc.kill()
            return False, time.time() - t0, "timeout"
    ok = done(results, j)
    return ok, time.time() - t0, "" if ok else f"exit {proc.returncode}"


def run_stage(results, name, jobs, args, log):
    todo = [j for j in jobs if not done(results, j)]
    log(f"stage {name}: {len(jobs)} flights, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return
    todo.sort(key=lambda j: -j["expect"])                         # longest first
    cores = queue.Queue()
    for c in (getattr(args, "core_list", None) or range(args.first_core, args.first_core + args.workers)):
        cores.put(c)
    stats = {"done": len(jobs) - len(todo), "failed": 0}

    def work(j):
        core = cores.get()
        try:
            for attempt in (1, 2):
                ok, secs, why = run_job(results, j, core, args)
                if ok:
                    break
                log(f"  FAILED {j['tag']} ({why}), attempt {attempt}")
        finally:
            cores.put(core)
        stats["done" if ok else "failed"] += 1
        with open(results / "status.json", "w") as fh:
            json.dump({"stage": name, "total": len(jobs), **stats, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
        if stats["done"] % 10 == 0 or not ok:
            log(f"  {name}: {stats['done']}/{len(jobs)} done, {stats['failed']} failed (last {j['tag']}, {secs:.0f}s)")
        if not ok:
            with open(results / "failures.jsonl", "a") as fh:
                fh.write(json.dumps({"tag": j["tag"], "stage": name, "why": why}) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    log(f"stage {name} finished: {stats['done']}/{len(jobs)} done, {stats['failed']} failed")


# ---------------------------------------------------------------- metrics used for selecting settings
def norm_auc(run_dir, map_id, horizon):
    """Area under the occupied variance (divided by its initial value) over the first `horizon` seconds."""
    summ = json.loads((run_dir / f"map_{map_id}_summary.json").read_text())
    rows = np.loadtxt(run_dir / f"map_{map_id}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
    t = np.concatenate([[0.0], rows[:, 1]])
    v = np.concatenate([[1.0], rows[:, 2] / max(summ["initial_occupied_variance"], 1e-12)])
    t_h = np.append(t[t < horizon], horizon)
    v_h = np.interp(t_h, t, v)                                    # holds the last value past the final step
    return float(_trapz(v_h, t_h))


def collect(results, stage, labels, maps, horizon):
    """{label: {(map, seed): auc}} for the flights that finished."""
    table = {}
    for lab in labels:
        table[lab] = {}
        for m in maps:
            for s in SEEDS:
                d = next(iter((results / stage).glob(f"*_map_NAIP_{m}_viz_{lab}_m{m}_s{s}")), None)
                if d is not None and (d / f"map_{m}_summary.json").exists():
                    table[lab][(m, s)] = norm_auc(d, m, horizon)
    return table


def pick(table, candidates, log, what):
    """Best candidate by mean AUC over the (map, seed) pairs every candidate has; lower is better."""
    keys = set.intersection(*[set(table.get(c, {})) for c in candidates]) if all(table.get(c) for c in candidates) else set()
    if not keys:
        log(f"  select {what}: no complete results, keeping the default {candidates[0]}")
        return candidates[0]
    scores = {c: float(np.mean([table[c][k] for k in keys])) for c in candidates}
    best = min(scores, key=scores.get)
    log(f"  select {what}: " + ", ".join(f"{c}={v:.2f}" for c, v in scores.items()) + f"  -> {best}  ({len(keys)} flights each)")
    return best


# ---------------------------------------------------------------- stage definitions
def stage_a_jobs(args):
    jobs, H = [], args.wallclock
    for m in args.val:
        for i in (5, 10, 25, 50):
            jobs.append(job("A", f"cmaes_i{i}_c40", "cmaes", m, 1, {"CMA_PREDICTIVE_MAXITER": i, "EXECUTION_CHUNK": 40, "WALLCLOCK_SECONDS": H}, H))
        jobs.append(job("A", "cmaes_i10_c20", "cmaes", m, 1, {"CMA_PREDICTIVE_MAXITER": 10, "EXECUTION_CHUNK": 20, "WALLCLOCK_SECONDS": H}, H))
        for eta in (0.0, 0.5, 1.0):
            for s in (1, 2):
                jobs.append(job("A", f"diffusion_eta{eta}_c20", "diffusion", m, s, {"ETA": eta, "EXECUTION_CHUNK": 20, "WALLCLOCK_SECONDS": H}, H))
        jobs.append(job("A", "diffusion_eta0.0_c40", "diffusion", m, 1, {"ETA": 0.0, "EXECUTION_CHUNK": 40, "WALLCLOCK_SECONDS": H}, H))
        jobs.append(job("A", "diffusion_eta0.0_c20_ck1550", "diffusion", m, 1,
                        {"ETA": 0.0, "EXECUTION_CHUNK": 20, "DIFFUSION_CHECKPOINT": CKPT_1550, "WALLCLOCK_SECONDS": H}, H))
        for s in (1, 2):
            jobs.append(job("A", "mdn_sample_c20", "mdn", m, s, {"MDN_SELECT": "sample", "EXECUTION_CHUNK": 20, "WALLCLOCK_SECONDS": H}, H))
        jobs.append(job("A", "mdn_argmax_c20", "mdn", m, 1, {"MDN_SELECT": "argmax", "EXECUTION_CHUNK": 20, "WALLCLOCK_SECONDS": H}, H))
        jobs.append(job("A", "mdn_sample_c40", "mdn", m, 1, {"MDN_SELECT": "sample", "EXECUTION_CHUNK": 40, "WALLCLOCK_SECONDS": H}, H))
        for c in (20, 40):
            jobs.append(job("A", f"imitatetrans_c{c}", "imitatetrans", m, 1, {"EXECUTION_CHUNK": c, "WALLCLOCK_SECONDS": H}, H))
    if getattr(args, "tune", "all") == "expert":                  # only the expert budget depends on the hardware
        jobs = [j for j in jobs if j["planner"] == "cmaes"]
    return jobs


def choose_settings(results, args, log):
    H = args.wallclock
    labels = ["cmaes_i5_c40", "cmaes_i10_c40", "cmaes_i25_c40", "cmaes_i50_c40", "cmaes_i10_c20", "diffusion_eta0.0_c20", "diffusion_eta0.5_c20",
              "diffusion_eta1.0_c20", "diffusion_eta0.0_c40", "diffusion_eta0.0_c20_ck1550", "mdn_sample_c20", "mdn_argmax_c20", "mdn_sample_c40",
              "imitatetrans_c20", "imitatetrans_c40"]
    t = collect(results, "A", labels, args.val, H)
    chosen = dict(DEFAULTS)
    chosen.update(getattr(args, "carry", None) or {})
    best = pick(t, ["cmaes_i10_c40", "cmaes_i5_c40", "cmaes_i25_c40", "cmaes_i50_c40"], log, "CMA-ES iterations")
    chosen["cmaes_iters"] = int(best.split("_i")[1].split("_")[0])
    chosen["cmaes_chunk"] = 20 if pick(t, ["cmaes_i10_c40", "cmaes_i10_c20"], log, "CMA-ES chunk") == "cmaes_i10_c20" else 40
    if getattr(args, "tune", "all") == "expert":
        (results / "chosen_settings.json").write_text(json.dumps(chosen, indent=2))
        log(f"chosen settings (expert re-tuned, the rest carried over): {chosen}")
        return chosen
    eta = pick(t, ["diffusion_eta0.0_c20", "diffusion_eta0.5_c20", "diffusion_eta1.0_c20"], log, "diffusion DDIM noise")
    chosen["diffusion_eta"] = float(eta.split("_eta")[1].split("_")[0])
    chosen["diffusion_chunk"] = 20 if pick(t, ["diffusion_eta0.0_c20", "diffusion_eta0.0_c40"], log, "diffusion chunk") == "diffusion_eta0.0_c20" else 40
    chosen["diffusion_ckpt"] = "1550" if pick(t, ["diffusion_eta0.0_c20", "diffusion_eta0.0_c20_ck1550"], log, "diffusion checkpoint") .endswith("ck1550") else "1200"
    chosen["mdn_select"] = "argmax" if pick(t, ["mdn_sample_c20", "mdn_argmax_c20"], log, "MDN selection") == "mdn_argmax_c20" else "sample"
    chosen["mdn_chunk"] = 20 if pick(t, ["mdn_sample_c20", "mdn_sample_c40"], log, "MDN chunk") == "mdn_sample_c20" else 40
    chosen["imitate_chunk"] = 20 if pick(t, ["imitatetrans_c20", "imitatetrans_c40"], log, "ImitateTrans chunk") == "imitatetrans_c20" else 40
    (results / "chosen_settings.json").write_text(json.dumps(chosen, indent=2))
    log(f"chosen settings: {chosen}")
    return chosen


def planner_configs(ch, H, paced, steps):
    """label -> (planner, env). One entry per compared planner, with the settings chosen on the validation maps."""
    wc = {"WALLCLOCK_SECONDS": H, "TIMEALLOTED": 4000} if paced else {"WALLCLOCK_SECONDS": 0, "ENFORCE_MIN_STEP_TIME": 0, "TIMEALLOTED": steps}
    ck = {"DIFFUSION_CHECKPOINT": CKPT_1550} if ch["diffusion_ckpt"] == "1550" else {}
    return {
        "lawnmower": ("lawnmower", {**wc}),
        "greedy": ("realgreedy", {**wc}),
        "cmaes_expert": ("cmaes", {**wc, "CMA_PREDICTIVE_MAXITER": ch["cmaes_iters"], "EXECUTION_CHUNK": ch["cmaes_chunk"]}),
        "imitatetrans": ("imitatetrans", {**wc, "EXECUTION_CHUNK": ch["imitate_chunk"]}),
        "mdn": ("mdn", {**wc, "MDN_SELECT": ch["mdn_select"], "EXECUTION_CHUNK": ch["mdn_chunk"]}),
        "diffusion": ("diffusion", {**wc, "ETA": ch["diffusion_eta"], "EXECUTION_CHUNK": ch["diffusion_chunk"], **ck}),
    }


def stage_main_jobs(ch, args, stage, paced, steps=225):
    H, jobs = args.wallclock, []
    cfg = planner_configs(ch, H, paced, steps)
    for m in args.test:
        for label, (planner, env) in cfg.items():
            for s in SEEDS:
                jobs.append(job(stage, label, planner, m, s, env, H if paced else 90))
        other = "argmax" if ch["mdn_select"] == "sample" else "sample"                      # the other MDN rule, one seed
        jobs.append(job(stage, f"mdn_{other}", "mdn", m, 1, {**cfg["mdn"][1], "MDN_SELECT": other}, H if paced else 90))
    cma200 = {"CMA_PREDICTIVE_MAXITER": args.long_iters, "CMA_PREDICTIVE_MAXFEVALS": 4000, "EXECUTION_CHUNK": ch["cmaes_chunk"]}
    wc = cfg["lawnmower"][1]
    maps200 = args.test if paced else args.test[:6]
    for m in maps200:
        jobs.append(job(stage, "cmaes_200", "cmaes", m, 1, {**wc, **cma200}, H if paced else 1500))
    return jobs


def stage_d_jobs(ch, args):
    H = args.corner_wallclock
    jobs = []
    for label, (planner, env) in planner_configs(ch, H, True, 0).items():
        for s in SEEDS:
            jobs.append(job("D", label, planner, CORNER_MAP, s, {**env, "WALLCLOCK_SECONDS": H, "START_X": 50.0, "START_Y": 50.0}, H))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--first-core", type=int, default=4, help="first logical CPU to use (4-11 are the 8 efficiency cores of the i7-1255U)")
    ap.add_argument("--stages", default="ABCDE")
    ap.add_argument("--results", type=Path, default=None)
    ap.add_argument("--cores", default="", help="explicit comma-separated logical CPUs to pin to, one flight each (overrides --first-core/--workers)")
    ap.add_argument("--labels", default="", help="comma-separated planner labels to keep in stage B (default all)")
    ap.add_argument("--tune", choices=["all", "expert"], default="all", help="expert: stage A re-tunes only the CMA-ES budget")
    ap.add_argument("--carry-settings", type=Path, default=None, help="chosen_settings.json whose values are kept for whatever stage A does not re-tune")
    args = ap.parse_args()
    args.core_list = [int(c) for c in args.cores.split(",") if c.strip()] or None
    if args.core_list:
        args.workers = len(args.core_list)
    args.carry = json.loads(args.carry_settings.read_text()) if args.carry_settings else None
    args.val, args.test = list(VAL), list(TEST)
    args.wallclock, args.corner_wallclock, args.long_iters = 150.0, 600.0, 200
    if args.smoke:
        args.val, args.test, args.wallclock, args.corner_wallclock, args.long_iters = VAL[:2], TEST[:2], 20.0, 25.0, 30
        SEEDS[:] = [1]
    results = args.results or (ROOT / "results" / ("smoke" if args.smoke else "overnight"))
    log = Log(results / "overnight.log")

    if args.dry_run:
        ch = dict(DEFAULTS)
        for name, jobs in (("A", stage_a_jobs(args)), ("B", stage_main_jobs(ch, args, "B", True)), ("C", stage_main_jobs(ch, args, "C", False)), ("D", stage_d_jobs(ch, args))):
            secs = sum(j["expect"] for j in jobs)
            print(f"stage {name}: {len(jobs):4d} flights, ~{secs / 3600:5.1f} core-hours, ~{secs / args.workers / 3600:4.1f} h with {args.workers} workers")
        return

    if os.name == "nt":                                           # keep the machine awake while this process runs (no setting is changed)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    busy = psutil.cpu_percent(interval=5)
    log(f"start: results in {results}; workers {args.workers} on logical CPUs {args.first_core}-{args.first_core + args.workers - 1}; CPU busy before start: {busy:.0f}%")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    (results / "run_info.json").write_text(json.dumps({"commit": commit, "smoke": args.smoke, "val": args.val, "test": args.test, "seeds": SEEDS,
                                                       "wallclock": args.wallclock, "corner_wallclock": args.corner_wallclock,
                                                       "cores": args.core_list or [args.first_core, args.first_core + args.workers - 1]}, indent=2))

    if "A" in args.stages:
        run_stage(results, "A", stage_a_jobs(args), args, log)
    chosen_path = results / "chosen_settings.json"
    chosen = choose_settings(results, args, log) if "A" in args.stages or not chosen_path.exists() else json.loads(chosen_path.read_text())
    if "B" in args.stages:
        b_jobs = stage_main_jobs(chosen, args, "B", True)
        if args.labels:
            b_jobs = [j for j in b_jobs if j["label"] in args.labels.split(",")]
        run_stage(results, "B", b_jobs, args, log)
    if "C" in args.stages:
        run_stage(results, "C", stage_main_jobs(chosen, args, "C", False), args, log)
    if "D" in args.stages:
        run_stage(results, "D", stage_d_jobs(chosen, args), args, log)
    if "E" in args.stages:
        for script in ("analysis/summarize_overnight.py", "analysis/state_shift_check.py"):
            cmd = [sys.executable, script, "--root", str(results), "--horizon", str(args.wallclock), "--corner-horizon", str(args.corner_wallclock)]
            log(f"running {script}")
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            (results / f"{Path(script).stem}.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf8")
            log(f"  {script} exit {r.returncode}")
    log("all stages finished")


if __name__ == "__main__":
    main()
