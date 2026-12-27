"""Run from build/metal: python3 ../../tests/solvers/metal_gamg_profile.py fresh_dir 1000 3 3 > results.csv"""
import csv
import filecmp
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from metal_cavity_compare import configure, difference, inspect_log, metrics, prepare


def profile(case, steps, gpu_p, gpu_u):
    log = case.with_suffix('.log').read_text()
    records = re.findall(r'^MetalProfile (\w+) (.+)$', log, re.M)
    result = []
    for solver, enabled in [('GAMGMetalPCG', gpu_p), ('DILUMetalPBiCGStab', gpu_u)]:
        rows = [dict(pair.split('=') for pair in data.split()) for name, data in records if name == solver]
        if len(rows) != (2*steps if enabled else 0):
            raise ValueError((case, solver, len(rows)))
        result.extend(sum(int(r[k]) for r in rows) for k in ('iterations', 'dispatches', 'precon', 'batches'))
        result.extend(sum(float(r[k]) for r in rows) for k in ('gpu_s', 'encode_s'))
    return result


def run(root, side, steps, repeats):
    base, env = prepare(root, side, steps)
    env['VELA_METAL_PROFILE'] = '1'
    out = csv.writer(sys.stdout)
    keys = ['iterations', 'dispatches', 'precon', 'batches', 'gpu_s', 'encode_s']
    out.writerow(['cells', 'steps', 'trial', 'mode', 'wall_s', *metrics,
                  *[f'{f}_{k}' for f in ('p', 'U') for k in keys], 'U_rel_L2', 'p_rel_L2', 'identical_to_unfused'])
    modes = ['cpu', 'unfused', 'fused', 'pressure_only']
    errors = {}
    for trial in range(repeats):
        cases, rows = {}, {}
        k = trial % len(modes)
        for mode in modes[k:] + modes[:k]:
            case = root/f'{mode}_{trial}'
            cases[mode] = case
            shutil.copytree(base, case)
            gp, gu = mode != 'cpu', mode in ('unfused', 'fused')
            configure(case, 'GAMG', 'DILU', gp, gu, 'metalSmoother GaussSeidel; ')
            env.pop('VELA_METAL_UNFUSED', None)
            if mode == 'unfused':
                env['VELA_METAL_UNFUSED'] = '1'
            print('Running', case, file=sys.stderr, flush=True)
            with case.with_suffix('.log').open('w') as log:
                start = time.perf_counter()
                subprocess.run(['./vela', '-case', case], stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
                elapsed = time.perf_counter()-start
            rows[mode] = [side**2, steps, trial, mode, elapsed, *inspect_log(case, steps, gu, gp),
                          *profile(case, steps, gp, gu)]
        def same(a, b):
            return all(filecmp.cmp(a/f'{steps/10000:g}'/f, b/f'{steps/10000:g}'/f, shallow=False)
                       for f in ('U', 'p'))
        for mode, case in cases.items():
            if mode == 'cpu':
                diff = [0, 0]
            elif mode in errors and same(case, root/f'{mode}_0') and same(cases['cpu'], root/'cpu_0'):
                diff = errors[mode]
            else:
                diff = [difference(cases['cpu'], case, steps, f) for f in ('U', 'p')]
                errors.setdefault(mode, diff)
            out.writerow([*rows[mode], *diff, same(case, cases['unfused']) if mode == 'fused' else ''])
        sys.stdout.flush()


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), *map(int, sys.argv[2:]))
