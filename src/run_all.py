"""Job runner for the full 2025 experiments (docs/protocol_2025.md).

Every experiment is split into small jobs (one tuning configuration, one seed, ...). Several workers can run
at the same time; each takes the next job whose dependencies are done. A job that was interrupted is taken
over by the next worker and continues from its per-epoch checkpoint.

usage: python src/run_all.py worker      # run jobs until none is left
       python src/run_all.py status      # list job states
"""
import os, sys, json, time, subprocess, itertools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "2025")
JOBDIR = os.path.join(OUT, "jobs")
DATA = os.path.join(ROOT, "data", "PasutTJP_2025_perjam.xlsx")
PY = sys.executable
ENV = dict(os.environ, IGP_DATASET="2025", IGP_EXTRA_OUT=os.path.join(OUT, "extra"), OMP_NUM_THREADS="1",
           TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2")
TUNE, FINAL, CURVES = f"{OUT}/tune.jsonl", f"{OUT}/final", f"{OUT}/curves"
N_GRID = 16                                    # L x time x target x lr
SEEDS, SEEDS_K = range(41, 51), range(41, 46)
EXTRA_DEEP = ["ProbLSTM", "DeepAR", "GRU", "DLinear"]


def jobs():
    J = []   # (name, deps, argv, extra env)
    py = lambda script, *a: [PY, "-I", os.path.join(ROOT, "src", script), *a]
    tune_of = {}
    for kind in ["InformerGP", "LSTM"]:
        tune_of[kind] = [f"tune_{kind}_{j}" for j in range(N_GRID)]
    # 1. tuning of the proposed model and the main comparator, interleaved
    for j in range(N_GRID):
        for kind in ["InformerGP", "LSTM"]:
            J.append((f"tune_{kind}_{j}", [], py("tune.py", DATA, kind, TUNE, "0.5", "150"), {"TUNE_PART": f"{j}/{N_GRID}"}))
    # 2. final runs (10 seeds), proposed model, comparator and ablation
    for seed in SEEDS:
        for kind, dep in [("InformerGP", "InformerGP"), ("LSTM", "LSTM"), ("Informer-G", "InformerGP"), ("Informer", "InformerGP")]:
            J.append((f"final_{kind}_{seed}", tune_of["InformerGP"] + tune_of["LSTM"],
                      py("final.py", DATA, TUNE, FINAL, kind, str(seed)), {}))
    # 3. loss curves
    for kind in ["InformerGP", "LSTM", "Informer-G", "Informer"]:
        J.append((f"curves_{kind}", [f"final_InformerGP_41", f"final_LSTM_41"],
                  py("curves.py", DATA, f"{FINAL}/selected_configs.json", CURVES, kind), {}))
    # 4. kernel sensitivity (5 seeds each)
    for seed in SEEDS_K:
        for kind in ["InformerGP-per", "InformerGP-se", "InformerGP-fixp"]:
            J.append((f"final_{kind}_{seed}", tune_of["InformerGP"] + tune_of["LSTM"],
                      py("final.py", DATA, TUNE, FINAL, kind, str(seed)), {}))
    # 5. input-length sensitivity (validation only)
    for kind in ["InformerGP", "LSTM"]:
        for L in [24, 48, 96, 168, 336]:
            J.append((f"senslen_{kind}_{L}", tune_of[kind], py("sens_len.py", DATA, TUNE, f"{OUT}/sens_len.jsonl", kind, str(L)), {}))
    # 6. additional comparison methods
    xb = lambda *a: py("extra_baselines.py", *a)
    J.append(("extra_GPR", [], xb("gpr"), {}))
    J.append(("extra_SARIMA", [], xb("sarima"), {}))
    for kind in EXTRA_DEEP:
        tj = []
        for j in range(N_GRID):
            if kind == "DeepAR" and (j // 2) % 2 == 1:       # DeepAR: raw target only
                continue
            tj.append(f"xtune_{kind}_{j}")
            J.append((tj[-1], [], xb("tune", kind, "150"), {"TUNE_PART": f"{j}/{N_GRID}"}))
        for seed in SEEDS:
            J.append((f"xfinal_{kind}_{seed}", tj, xb("final", kind, str(seed)), {}))
    # 7. cost
    os.makedirs(f"{OUT}/analysis", exist_ok=True)
    J.append(("cost", [n for n, *_ in J],          # last, alone, so that the timing is not disturbed
              py("cost.py", DATA, f"{FINAL}/selected_configs.json", f"{OUT}/analysis/table_params.csv"), {}))
    return J


def state(name):
    if os.path.exists(f"{JOBDIR}/{name}.done"):
        return "done"
    lock = f"{JOBDIR}/{name}.lock"
    if os.path.exists(lock):
        try:
            pid = int(open(lock).read())
            os.kill(pid, 0)
            return "running"
        except (ValueError, ProcessLookupError, PermissionError, FileNotFoundError):
            return "stale"
    if os.path.exists(f"{JOBDIR}/{name}.failed"):
        return "failed"
    return "todo"


def claim(name):
    lock = f"{JOBDIR}/{name}.lock"
    if state(name) == "stale":
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    return True


def worker():
    os.makedirs(JOBDIR, exist_ok=True)
    log = open(f"{OUT}/worker_{os.getpid()}.log", "a")
    while True:
        J = jobs()
        st = {n: state(n) for n, *_ in J}
        ready = [j for j in J if st[j[0]] in ("todo", "stale") and all(st[d] == "done" for d in j[1])]
        if not ready:
            if all(s in ("done", "failed") for s in st.values()):
                print("all jobs finished", flush=True); return
            time.sleep(60); continue
        name, deps, argv, env = ready[0]
        if not claim(name):
            time.sleep(1); continue
        log.write(f"{time.strftime('%F %T')} start {name}\n"); log.flush()
        r = subprocess.Popen(argv, env=dict(ENV, **env), stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        open(f"{JOBDIR}/{name}.lock", "w").write(str(r.pid))   # the job stays locked while its process lives
        r.wait()
        if r.returncode == 0:
            open(f"{JOBDIR}/{name}.done", "w").write(time.strftime("%F %T"))
        else:
            open(f"{JOBDIR}/{name}.failed", "w").write(str(r.returncode))
        os.remove(f"{JOBDIR}/{name}.lock")
        log.write(f"{time.strftime('%F %T')} end {name} rc={r.returncode}\n"); log.flush()


def status():
    from collections import Counter
    J = jobs()
    c = Counter(state(n) for n, *_ in J)
    print(dict(c), "of", len(J))
    for n, *_ in J:
        s = state(n)
        if s in ("running", "failed", "stale"):
            print(" ", s, n)


if __name__ == "__main__":
    {"worker": worker, "status": status}[sys.argv[1]]()
