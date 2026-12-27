"""1000 x 1000 cavity, 100 steps. Run from build/metal.
python3 -B ../../tests/solvers/metal_sustained.py run FRESH_DIR PATH_TO_V16 PATH_TO_NEW
python3 -B ../../tests/solvers/metal_sustained.py report EXISTING_DIR
"""
import csv
import filecmp
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from metal_cavity_compare import configure, prepare


def run(root, old, new):
    template, env = prepare(root, 1000, 100)
    configure(template, 'GAMG', 'DILU', True, True, 'metalSmoother GaussSeidel; ')
    path = template/'system/controlDict'
    cfg = path.read_text().replace('writeInterval 100;', 'writeInterval 10;')
    cfg = re.sub(r'endTime [\d.]+; deltaT [\d.]+;', 'endTime 0.000100; deltaT 0.000001;', cfg)
    path.write_text(cfg)
    env.pop('VELA_METAL_UNFUSED', None)
    env['VELA_METAL_PROFILE'] = '1'
    for name, exe in [('base', old), ('opt', new)]:
        shutil.copytree(template, root/name)
        with (root/(name+'.log')).open('w') as log:
            subprocess.run(['/usr/bin/time', '-l', str(Path(exe).resolve()), '-case', name],
                           env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)


def parse(root, name):
    log = (root/(name+'.log')).read_text()
    blocks = re.split(r'^Time = ', log, flags=re.M)
    co = [float(x) for x in re.findall(r'Courant Number mean: \S+ max: (\S+)', log.split('Starting time loop')[-1])]
    if len(blocks) != 101 or len(co) != 100 or '\nEnd\n' not in log:
        raise ValueError(f'{name}: incomplete run')
    data = []
    for step, body in enumerate(blocks[1:], 1):
        t = float(body.splitlines()[0])
        if t != step/1e6:
            raise ValueError((name, step, t))
        row = dict(mode=name, step=step, time_s=t, Co_max=co[step-1])
        for field, method in [('p', 'GAMGMetalPCG'), ('U', 'DILUMetalPBiCGStab')]:
            stats = [dict(item.split('=') for item in line.split()) for line in
                     re.findall(r'^MetalProfile '+method+r' (.+)$', body, re.M)]
            solves = re.findall(method+r': +Solving for (\w+), .*?Final residual = (\S+), No Iterations (\d+)', body)
            expected = ['p', 'p'] if field == 'p' else ['Ux', 'Uy']
            if len(stats) != 2 or [v[0] for v in solves] != expected:
                raise ValueError((name, step, method))
            for key in ('iterations', 'dispatches', 'precon', 'batches', 'gpu_s', 'encode_s'):
                convert = float if key.endswith('_s') else int
                row[field+'_'+key] = sum(convert(s[key]) for s in stats)
            residuals = [float(v[1]) for v in solves]
            if not all(0 <= r <= 1e-9 for r in residuals) or sum(int(v[2]) for v in solves) != row[field+'_iterations']:
                raise ValueError((name, step, solves))
            row[field+'_residual'] = max(residuals)
        continuity = re.findall(r'sum local = (\S+), global = (\S+), cumulative = (\S+)', body)
        if len(continuity) != 2 or not all(math.isfinite(float(v)) for c in continuity for v in c):
            raise ValueError((name, step, continuity))
        for key, vals in zip(('local_max', 'global_abs_max', 'cumulative_abs_max'), zip(*continuity)):
            row[key] = max(abs(float(x)) for x in vals)
        row['elapsed_rounded_s'] = int(re.search(r'ClockTime = (\d+) s', body)[1])
        if not all(math.isfinite(v) for k, v in row.items() if k != 'mode'):
            raise ValueError(row)
        data.append(row)
    totals = dict(mode=name, real_s=float(re.search(r'([\d.]+) real ', log)[1]),
                  loop_s=float(re.search(r'100 time steps ([\d.]+) s', log)[1]),
                  write_s=float(re.search(r'writing ([\d.]+) s', log)[1]),
                  footprint_B=int(re.search(r'(\d+)  peak memory footprint', log)[1]))
    for key in data[0]:
        if key.endswith(('_iterations', '_dispatches', '_precon', '_batches', '_gpu_s', '_encode_s')):
            totals[key] = sum(r[key] for r in data)
        elif key.endswith(('_residual', '_max')):
            totals[key] = max(r[key] for r in data)
    return data, totals


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def report(root):
    a, at = parse(root, 'base')
    b, bt = parse(root, 'opt')
    for x, y in zip(a, b):
        for key in ['p_iterations', 'U_iterations', 'p_residual', 'U_residual']:
            if x[key] != y[key]:
                raise ValueError((key, x['step']))
        for field in ('U', 'p'):
            key = field+'_identical'
            x[key] = y[key] = ''
            if x['step'] % 10 == 0:
                files = [root/m/f"{x['time_s']:g}"/field for m in ('base', 'opt')]
                if not filecmp.cmp(*files, shallow=False):
                    raise ValueError(files)
                x[key] = y[key] = True
    # Metal command buffer durations exclude CPU work. Unlike ClockTime,
    # these samples are available at finer than one-second resolution.
    windows = []
    for start in range(0, 100, 10):
        row = dict(first=start+1, last=start+10)
        for data in (a, b):
            group = data[start:start+10]
            prefix = group[0]['mode'] + '_'
            for k in ('p_iterations', 'p_gpu_s', 'p_precon', 'U_gpu_s'):
                row[prefix+k] = sum(r[k] for r in group)
            row[prefix+'p_ms_per_iter'] = 1000 * row[prefix+'p_gpu_s']/row[prefix+'p_iterations']
        row['p_gpu_reduction_pct'] = 100 * (1 - row['opt_p_gpu_s']/row['base_p_gpu_s'])
        windows.append(row)
    write_csv(root/'windows.csv', windows)
    write_csv(root/'steps.csv', a+b)
    write_csv(root/'summary.csv', [at, bt])


if __name__ == '__main__':
    folder = Path(sys.argv[2]).resolve()
    if sys.argv[1] == 'run':
        run(folder, *sys.argv[3:])
    elif sys.argv[1] != 'report':
        raise ValueError('expected run or report')
    report(folder)
