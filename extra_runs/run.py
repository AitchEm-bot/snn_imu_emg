"""Do all the extra runs in plan.py. Safe to stop and start again at any point.

    python extra_runs/run.py --dry-run       # what is left to do
    python extra_runs/run.py --smoke         # every kind of run once, tiny, to a throwaway folder
    python extra_runs/run.py                 # everything
    python extra_runs/run.py --stages core   # one part

Two things happen side by side. One process trains the spiking networks in stacks
on the GPU (snn_lane.py). Several others each take one person and one sensor set
and train every CNN that needs it (cnn_worker.py), sharing the same GPU. Without
a GPU both still work, only slower.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from configs import cnn_config, data_config, write_all
from plan import ARMS, ENCODERS, PEOPLE, ROOT, STAGES

HERE = Path(__file__).resolve().parent
UNI = ROOT / "results/uni"
# Memory one CNN process needs, in GB: (main memory, GPU). Rounded up from what S10 used.
NEEDS = {"all": (9.0, 2.0), "imu": (9.0, 2.0), "imu8": (6.0, 1.6), "live": (8.0, 1.8), "emg": (3.5, 0.9)}


def cnn_steps(arm, person, seed, a):
    """Train with scripts/04, then score with scripts/09."""
    tree = a.extra / arm.tree
    out, score = tree / f"s{person}/cnn_s{seed}", tree / f"protocol_s{person}.seed{seed}.io.json"
    if score.exists():
        return []
    log = a.logs / f"{arm.tree}_s{person}_{seed}"
    people = [p for p in PEOPLE if p != person] if arm.transfer else [person]
    data = str(data_config(arm.data, person, a.extra, multi=arm.transfer))
    windows, val, epochs = (256, 64, 2) if a.smoke else (arm.windows, 500, arm.epochs)
    common = ["--encoder-config", ENCODERS, "--cache-dir", str(a.cache), "--data-config", data,
              "--max-val-windows", str(val)]
    train = ["scripts/04_train_cnn.py", *common, "--subjects", *map(str, people), "--seed", str(seed),
             "--max-windows", str(windows), "--epochs", str(epochs), "--cnn-config", str(cnn_config(arm.lr, a.extra)),
             "--width-sweep", *map(str, arm.widths), "--out", str(out), "--device", "{device}"]
    test = ["scripts/09_protocol_comparison.py", *common, "--subjects", str(person), "--no-calibrate-targets",
            "--max-windows", str(8000 if arm.transfer else windows), "--cnn-models", str(out / "models"),
            "--snn-checkpoint", str(out / "none.pt"), "--out", str(score)]
    return [{"out": str(out / "cnn_training.json"), "argv": train, "log": f"{log}.log"},
            {"out": str(score), "argv": test, "log": f"{log}_proto.log"}]


def cnn_jobs(a):
    """One job per stage, sensor set and person, so the data is prepared once per job."""
    jobs = {}
    for arm in ARMS:
        if arm.net != "cnn" or arm.stage not in a.stages:
            continue
        people, seeds = (arm.people[-1:], arm.seeds[:1]) if a.smoke else (arm.people, arm.seeds)
        for person in people:
            steps = [s for seed in seeds for s in cnn_steps(arm, person, seed, a)]
            if steps:
                key = (STAGES.index(arm.stage), arm.data, arm.windows, arm.transfer, person)
                job = jobs.setdefault(key, {"name": f"{arm.stage} {arm.data} S{person}", "steps": [], "models": 0, "work": 0, "stage": arm.stage,
                                            "needs": (30.0, 1.6) if arm.transfer else
                                            NEEDS.get(arm.data, (6.0, 1.4))})
                job["steps"] += steps
                job["models"] += len(arm.widths) * len(steps) // 2
                job["work"] += len(steps) // 2 * arm.epochs * arm.windows / 8000 * sum(0.5 + w for w in arm.widths)
    people = PEOPLE[-1:] if a.smoke else PEOPLE
    if "ridge" in a.stages:
        for p in people:
            steps = [{"out": str(a.extra / f"r4/s{p}.{arm}.json"), "log": str(a.logs / f"r4_s{p}_{arm}.log"),
                      "argv": ["scripts/11_ridge_baseline.py", "--data-config", str(a.extra / f"configs/r4_{arm}.yaml"),
                               "--subjects", str(p), "--encoder-config", ENCODERS, "--cache-dir", str(a.cache),
                               "--max-windows", "256" if a.smoke else "8000", "--max-val-windows", "500",
                               "--label", arm, "--out", str(a.extra / f"r4/s{p}.{arm}.json")]}
                     for arm in ("all", "emg")]
            steps = [s for s in steps if not Path(s["out"]).exists()]
            if steps:
                jobs[STAGES.index("ridge"), "", 0, False, p] = {
                    "name": f"ridge S{p}", "steps": steps, "models": len(steps), "work": 30, "stage": "ridge", "needs": (8.0, 0.6)}
    # Within a stage, the slow sensor sets first: a long job left to the end leaves cores idle.
    return [jobs[k] for k in sorted(jobs, key=lambda k: (k[0], -jobs[k]["needs"][0], k[4]))]


def error_jobs(a):
    """Error in glove units for every saved model (scripts/14). Spiking networks were
    scored on the GPU already, so their numbers are copied in and scripts/14 skips them."""
    jobs = []
    for p in PEOPLE[-1:] if a.smoke else PEOPLE:
        steps = []
        for sensors, old in (("all", [UNI / f"s{p}", *sorted(UNI.glob(f"capacity/*/s{p}"))]),
                             ("emg", [UNI / f"emg_only/s{p}"])):
            trees = [x.tree for x in ARMS if x.data == sensors and x.windows == 8000 and x.lr is None
                     and not x.tree.startswith("check_cnn")]
            roots = [r for r in old + [a.extra / t / f"s{p}" for t in trees] if r.is_dir()] if not a.smoke else \
                    [r for r in [a.extra / t / f"s{p}" for t in trees] if r.is_dir()]
            out = a.extra / f"r0/s{p}.{sensors}.json"
            known = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
            for t in trees:
                for f in (a.extra / t).glob(f"protocol_s{p}.seed*.io.json"):
                    glove = json.loads(f.read_text(encoding="utf-8")).get("glove_units")
                    seed = f.name.split("seed")[1].split(".")[0]
                    model = a.extra / t / f"s{p}/snn_s{seed}/models/snn.pt"
                    if glove and model.exists():
                        known[key_of(model)] = {k: {"joints": v, "doa": None} for k, v in glove.items()}
            models = [m for r in roots for pattern in ("cnn_s*/models/cnn_x*.pt", "snn_s*/models/snn.pt")
                      for m in r.glob(pattern)]
            if known:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(known, indent=2), encoding="utf-8")
            if any(key_of(m) not in known for m in models):
                config = "configs/data.yaml" if sensors == "all" else "configs/data_emg_only.yaml"
                steps.append({"out": str(out) + ".always", "log": str(a.logs / f"r0_s{p}_{sensors}.log"),
                              "argv": ["scripts/14_error_degrees.py", "--data-config", config, "--subject", str(p),
                                       "--encoder-config", ENCODERS, "--cache-dir", str(a.cache),
                                       "--doa", str(a.extra / "configs/doa.json"), "--out", str(out),
                                       "--roots", *map(str, roots)]})
        if steps:
            jobs.append({"name": f"error in glove units S{p}", "steps": steps, "models": 0, "work": 1, "stage": "error",
                         "needs": (9.0, 0.6)})
    return jobs


def key_of(model: Path) -> str:
    return model.resolve().relative_to(UNI).as_posix()


def memory():
    """Free main and GPU memory in GB."""
    try:
        import psutil
        ram = psutil.virtual_memory().available / 1e9
    except ImportError:
        ram = 10.0                                             # one or two processes at a time
    return ram, torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 1e9


def run_jobs(jobs, a, label, snn_running):
    """Run the jobs in order, as many at once as cores and memory allow. Returns failures."""
    (a.extra / "_queues").mkdir(parents=True, exist_ok=True)
    ram, gpu = memory()
    gpu = gpu - (6.0 if snn_running and gpu > 12 else 2.5 if snn_running else 0.5)      # leave room for the stacks
    waiting, running, failed, started = list(jobs), [], [], time.time()
    total, work = sum(j["models"] for j in jobs), sum(j["work"] for j in jobs)
    done, worked = 0, 0
    print(f"[{label}] {len(jobs)} job(s), {total} model(s), up to {a.jobs} at a time", flush=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    while waiting or running:
        for job, proc in running[:]:
            if proc.poll() is not None:
                running.remove((job, proc))
                done, worked = done + job["models"], worked + job["work"]
                if proc.returncode:
                    failed.append(job["name"])
                hours = (time.time() - started) / 3600
                print(f"[{label}] {'FAILED ' if proc.returncode else ''}{job['name']}; {done} of {total} model(s) in {hours:.2f} h, "
                      f"roughly {hours * (work - worked) / worked:.1f} h to go", flush=True)
        while waiting and len(running) < a.jobs:
            used = [sum(j["needs"][i] for j, _ in running) for i in (0, 1)]
            fits = [j for j in waiting if used[0] + j["needs"][0] <= ram and used[1] + j["needs"][1] <= gpu]
            job = fits[0] if fits else waiting[0] if not running else None      # never stall: try one alone
            if job is None:
                break
            waiting.remove(job)
            path = a.extra / "_queues" / (job["name"].replace(" ", "_") + ".json")
            path.write_text(json.dumps({**job, "test_windows": 128 if a.smoke else None}, indent=1), encoding="utf-8")
            running.append((job, subprocess.Popen([sys.executable, str(HERE / "cnn_worker.py"), str(path)],
                                                  cwd=ROOT, env=env)))
        time.sleep(0.5)
    return failed


def record_session(extra, device):
    """Note which code and packages each session used, and warn if the code changed between sessions."""
    import numpy
    import scipy
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    code = git("describe", "--always", "--tags") or "unknown"
    if git("status", "--porcelain", "--", "extra_runs", "scripts", "src", "configs"):
        code += " with local changes"
    log = extra / "sessions.txt"
    before = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    if before and f"code {code}," not in before[-1]:
        print(f"WARNING: the last session used other code ({before[-1]}). This one uses {code}. "
              "Finished runs are kept, so note in the paper if the change affects training.", flush=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC, code {code}, torch {torch.__version__}, "
                 f"numpy {numpy.__version__}, scipy {scipy.__version__}, {device}\n")


def drop_damaged(extra):
    """A session that dies while a file is being written can leave half of it. Redo those runs."""
    for f in [*extra.glob("*/*.json"), *extra.glob("*/s*/*/*_training.json")]:
        try:
            json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            print(f"removing a damaged file, its run will be repeated: {f.relative_to(extra)}")
            f.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    ap.add_argument("--jobs", type=int, default=0, help="CNN processes at once (default: from cores and memory)")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--extra", type=Path, default=UNI / "extra")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    smoke = UNI / "extra_smoke", ROOT / "results/logs/uni/extra_smoke"
    for folder in smoke:                                       # throwaway; must not be copied to Drive
        shutil.rmtree(folder, ignore_errors=True)
    for file in (ROOT / "data/processed/extra").glob("*_smoke_*"):
        file.unlink()
    if a.smoke:
        a.extra = smoke[0]
    a.logs = ROOT / "results/logs/uni" / a.extra.name
    drop_damaged(a.extra)
    a.jobs = a.jobs or max(1, (os.cpu_count() or 2) - (1 if torch.cuda.is_available() else 0))
    missing = [f"S{p}_A{r}" for p in PEOPLE for r in (1, 2, 3) if not (a.cache / f"S{p}_A{r}_native.npz").exists()]
    if missing:
        print(f"FATAL: {len(missing)} of 36 recordings are not in {a.cache} (first: {missing[0]})", file=sys.stderr)
        return 1
    write_all(a.extra, a.cache, sorted({x.lr for x in ARMS if x.lr and x.net == "cnn"}))
    a.logs.mkdir(parents=True, exist_ok=True)

    jobs = cnn_jobs(a)
    snn = [(x, p, s) for x in ARMS if x.net == "snn" and x.stage in a.stages
           for p in (x.people[-1:] if a.smoke else x.people) for s in (x.seeds[:1] if a.smoke else x.seeds)
           if not (a.extra / x.tree / f"energy_s{p}.seed{s}.json").exists()]
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
    print(f"{device}, {os.cpu_count()} cores, {memory()[0]:.0f} GB memory free, torch {torch.__version__}")
    print(f"to do: {sum(j['models'] for j in jobs)} CNN and ridge model(s) in {len(jobs)} job(s), "
          f"{len(snn)} spiking network(s) in {len({x.tree for x, _, _ in snn})} arm(s)", flush=True)
    if a.dry_run:
        return 0
    if not a.smoke:
        record_session(a.extra, device)

    lane = None
    if snn or "error" in a.stages:
        lane = subprocess.Popen([sys.executable, str(HERE / "snn_lane.py"), "--extra", str(a.extra), "--cache", str(a.cache),
                                 "--jobs", str(max(1, a.jobs // 3)), "--stages", *a.stages, *(["--smoke"] if a.smoke else [])],
                                cwd=ROOT)
        if not torch.cuda.is_available():
            lane.wait()                                        # on a CPU, side by side only slows both down
    try:
        failed = run_jobs(jobs, a, "cnn", lane is not None)
        if failed and len(failed) < len(jobs):                 # usually memory: once more, fewer at a time
            print(f"[cnn] trying {len(failed)} failed job(s) again, {max(1, a.jobs // 2)} at a time", flush=True)
            full, a.jobs = a.jobs, max(1, a.jobs // 2)
            failed = run_jobs(cnn_jobs(a), a, "cnn", lane is not None)
            a.jobs = full
        if lane and lane.wait():
            failed.append("spiking networks (see the messages above)")
        if "error" in a.stages:
            failed += run_jobs(error_jobs(a), a, "error", False)
    finally:
        if lane and lane.poll() is None:
            lane.terminate()
    if failed:
        print(f"\n{len(failed)} job(s) FAILED: {', '.join(failed)}\nLogs are in {a.logs}. "
              "Run this again: finished work is skipped.", file=sys.stderr)
        return 1
    if a.smoke:
        done = subprocess.run([sys.executable, str(HERE / "report.py"), "--extra", str(a.extra)], cwd=ROOT,
                              stdout=subprocess.DEVNULL).returncode
        if done:
            print("the report FAILED on the smoke results", file=sys.stderr)
            return 1
        for folder in smoke:
            shutil.rmtree(folder, ignore_errors=True)
        print("\nSmoke test passed: every kind of run, and the report, work on this machine.")
        return 0
    print("\nEverything asked for is done. Next: python extra_runs/report.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
