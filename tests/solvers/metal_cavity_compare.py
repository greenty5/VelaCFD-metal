"""Compare transient 2D cavity runs. Example: python3 metal_cavity_compare.py bench ./results 316 3 5
Run from the Metal build directory. Use 'long DIR SIDE' for 1000 GAMG/DILU steps, 'check DIR' for previously saved longCPU/longGPU.
"""
import csv
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def read(path):
    field = path.read_text().split("internalField", 1)[1]
    match = re.search(r'nonuniform\s+List<\w+>\s+(\d+)\s*\(', field)
    block = field[match.end():].split(';', 1)[0]
    values = list(map(float, block.replace('(', ' ').replace(')', ' ').split()))
    if len(values) != int(match[1])*(3 if path.name == 'U' else 1) or not all(map(math.isfinite, values)):
        raise ValueError(path)
    return values


def difference(reference, case, step, name, steps_per_second=10000):
    a, b = [read(folder / f'{step/steps_per_second:g}' / name) for folder in (reference, case)]
    if len(a) != len(b):
        raise ValueError('inconsistent mesh')
    x, y = (a[0], b[0]) if name == 'p' else (0., 0.)
    return math.sqrt(math.fsum(((u-x)-(v-y))**2 for u, v in zip(a, b))/math.fsum((u-x)**2 for u in a))


def inspect_log(case, steps, gpu_u, gpu_p):
    log = case.with_suffix('.log').read_text()
    times = re.findall(r'^Time = (\S+)', log, re.M)
    if '\nEnd\n' not in log or list(map(float, times)) != [i/10000 for i in range(1, steps+1)]:
        raise RuntimeError(case)
    solves = re.findall(r'(\w+): +Solving for (\w+), .*?Final residual = ([^,]+), No Iterations (\d+)', log)
    for field, expected, metal in [('Ux', steps, gpu_u), ('Uy', steps, gpu_u), ('p', steps*2, gpu_p)]:
        subset = [s for s in solves if s[1] == field]
        if len(subset) != expected or any(('Metal' in s[0]) != metal or not 0 <= float(s[2]) <= 1e-9 for s in subset):
            raise RuntimeError((case, field, len(subset), subset[:2]))
    continuity = re.findall(r'sum local = (\S+), global = (\S+), cumulative = (\S+)', log)
    if len(continuity) != 2*steps or not all(math.isfinite(float(v)) for row in continuity for v in row):
        raise ValueError(case)
    return [max(float(s[2]) for s in solves if s[1].startswith(field)) for field in ('U', 'p')] + [
        max(abs(float(v)) for v in col) for col in zip(*continuity)]


metrics = ['max_U_residual', 'max_p_residual', 'max_local', 'max_abs_global', 'max_abs_cumulative']


def configure(case, p, u, gp, gu, options=''):
    fp = case/'system/fvSolution'
    def solver(method, pre, gpu):
        return 'solver ' + ('Metal' if gpu else '') + method + '; preconditioner ' + pre + '; nVcycles 1; '
    data = re.sub(r'solver [^{}]+?(?=tolerance)', lambda m: solver('PCG', p, gp) + (options if gp else '')
                  if 'PCG' in m[0] else solver('PBiCGStab', u, gu), fp.read_text())
    fp.write_text(data)


def prepare(root, side, steps):
    root.mkdir(parents=True)
    base = root/'template'
    subprocess.run(['tests/test_metal_cavity', 'export', str(side), str(steps), 'MetalPCG', base],
                   check=True, stdout=sys.stderr)
    env = dict(os.environ, OMP_NUM_THREADS='1', VELA_SOLVER_SELECTION='exact', VELA_PCG_GAMG='0')
    return base, env


def long_run(root, side, pressure='GAMG'):
    if pressure not in ('GAMG', 'DIC'):
        raise ValueError('expected GAMG or DIC')
    base, env = prepare(root, side, 1000)
    control = base/'system/controlDict'
    control.write_text(control.read_text().replace('writeInterval 1000;', 'writeInterval 100;'))
    for name, gpu in [('longCPU', False), ('longGPU', True)]:
        case = root/name
        shutil.copytree(base, case)
        configure(case, pressure, 'DILU', gpu, gpu)
        with case.with_suffix('.log').open('w') as log:
            subprocess.run(['./vela', '-case', case], stdout=log, stderr=subprocess.STDOUT, check=True, env=env)


def bench(root, side, steps, repeats, out):
    base, env = prepare(root, side, steps)
    out.writerow(['cells', 'steps', 'p', 'U', 'trial', 'mode', 'wall_s', *metrics, 'U_rel_L2', 'p_rel_L2'])
    modes = ['cpu', 'pGPU', 'bothGPU']
    for p, u in [('GAMG', 'DILU'), ('DIC', 'DILU'), ('diagonal', 'diagonal')]:
        for trial in range(repeats):
            cases = {}
            rows = {}
            k = trial % 3
            for mode in modes[k:] + modes[:k]:
                case = root/f'{p}_{trial}_{mode}'
                cases[mode] = case
                shutil.copytree(base, case)
                gp, gu = mode != 'cpu', mode == 'bothGPU'
                configure(case, p, u, gp, gu)
                with case.with_suffix('.log').open('w') as log:
                    start = time.perf_counter()
                    subprocess.run(['./vela', '-case', case], stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
                    elapsed = time.perf_counter()-start
                rows[mode] = [side**2, steps, p, u, trial, mode, elapsed, *inspect_log(case, steps, gu, gp)]
            for mode, case in cases.items():
                out.writerow(rows[mode] + [difference(cases['cpu'], case, steps, f) for f in ('U', 'p')])
            sys.stdout.flush()


if __name__ == '__main__':
    root = Path(sys.argv[2]).resolve()
    out = csv.writer(sys.stdout)
    if sys.argv[1] == 'bench':
        bench(root, *map(int, sys.argv[3:]), out)
    elif sys.argv[1] in ('long', 'check'):
        if sys.argv[1] == 'long':
            long_run(root, int(sys.argv[3]), *sys.argv[4:])
        cpu, gpu = root/'longCPU', root/'longGPU'
        out.writerow(['step', 'U_rel_L2', 'p_rel_L2', *['cpu_'+k for k in metrics], *['gpu_'+k for k in metrics]])
        peaks = inspect_log(cpu, 1000, False, False) + inspect_log(gpu, 1000, True, True)
        for step in range(100, 1001, 100):
            out.writerow([step, *[difference(cpu, gpu, step, f) for f in ('U', 'p')], *peaks])
    else:
        raise ValueError('expected bench or check')
