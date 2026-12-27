"""Time the paired input decks exported by the Metal CTests using the vela CLI."""
import csv
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

build, decks = [Path(arg).resolve() for arg in sys.argv[1:]]
env = dict(os.environ, OMP_NUM_THREADS="1", VELA_SOLVER_SELECTION="exact", VELA_PCG_GAMG="0")


def run(case, method):
    source = decks / f"{case}_{method}"
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        for folder in ("0", "constant", "system"):
            shutil.copytree(source / folder, Path(tmp) / folder)
        start = time.perf_counter()
        result = subprocess.run([build / "vela", "-case", tmp], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
        seconds = time.perf_counter() - start
        log = result.stdout
        marker = "MetalPCG:" if method == "MetalPCG" else "diagonalPCG:"
        solves = log.count(marker + "  Solving for p,")
        if result.returncode or not solves or "End" not in log:
            raise RuntimeError(log[-1500:])
        if method == "MetalPCG" and "Metal device=" not in log:
            raise RuntimeError("Missing GPU identification")
        if case == "cavity" and solves != 40:
            raise RuntimeError("Incomplete cavity")
        if case != "cavity" and "SIMPLE solution converged in" not in log:
            raise RuntimeError("SIMPLE failed to converge")
        timing = re.search(r"(\d+) (?:time steps|iterations) ([\d.e+-]+) s", log)
        if not timing:
            raise RuntimeError("Missing solver timing")
        return seconds, solves, timing.group(2)


with (build / "metal_timings.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["case", "solver", "trial", "wall_seconds", "pressure_solves", "loop_seconds"])
    for case in ("cavity", "channel1", "channel2"):
        samples = {"PCG": [], "MetalPCG": []}
        for trial in range(1, 6):
            for method in (samples if trial % 2 else reversed(samples)):
                elapsed, solves, loop = run(case, method)
                writer.writerow([case, method, trial, elapsed, solves, loop])
                output.flush()
                samples[method].append(elapsed)
        for method, values in samples.items():
            print(case, method, statistics.median(values), min(values), max(values), flush=True)
