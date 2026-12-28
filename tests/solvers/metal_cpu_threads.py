#!/usr/bin/env python3
# VelaCFD - GPU-native finite-volume CFD
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""Compare Metal with single- and multi-threaded CPU solves on the lid-driven cavity.
Run from the directory of a build with both OpenMP and Metal:
python3 -B ../tests/solvers/metal_cpu_threads.py FRESH_DIR SIDE STEPS REPEATS MODE... > results.csv
MODE is cpu:THREADS (GAMG-PCG and DILU-PBiCGStab), gamg:THREADS (GAMG and symGaussSeidel) or
metal:THREADS[:KEY=VALUE...] (GAMG-PCG and diagonal PBiCGStab, with the host threads and entries of the pressure
solver; U.preconditioner=DILU changes that of U). The first MODE is the reference for the field differences. FRESH_DIR/template is the case, which openfoam_mpi.py can run as well.
The time step keeps nu*dt/h^2 = 10: with two pressure corrections, 1000 x 1000 cells diverged at 30 and at 100.
"""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from metal_mesh_suite import latest, values


def norm_difference(reference, case, name):
    a, b = [values(latest(c)/name) for c in (reference, case)]
    x, y = (a[0], b[0]) if name == 'p' else (0., 0.)
    return (sum(((u-x)-(v-y))**2 for u, v in zip(a, b))/sum((u-x)**2 for u in a))**0.5


def configure(case, metal, options):
    """Replace the exported solvers by GAMG-PCG for p and PBiCGStab for U."""
    path = case/'system/fvSolution'
    prefix = 'solver Metal' if metal else 'solver '
    velocity = options.pop('U.preconditioner', 'diagonal' if metal else 'DILU')
    options = ''.join(f'{k} {v}; ' for k, v in options.items())

    def entry(match):
        if 'PCG' in match[0]:
            return prefix+'PCG; preconditioner GAMG; nVcycles 1; '+options
        return prefix+'PBiCGStab; preconditioner '+velocity+'; '
    path.write_text(re.sub(r'solver [^{}]+?(?=tolerance)', entry, path.read_text()))


def setup(root, side, steps):
    root.mkdir(parents=True)
    template = root/'template'
    subprocess.run(['tests/test_metal_cavity', 'export', str(side), str(steps), 'MetalPCG', template], check=True,
                   stdout=sys.stderr)
    env = dict(os.environ, VELA_SOLVER_SELECTION='exact', VELA_PCG_GAMG='0')
    dt = 10*(0.1/side)**2/0.01
    control = template/'system/controlDict'
    control.write_text(re.sub(r'endTime [\d.]+; deltaT [\d.]+;', f'endTime {dt*steps:.12g}; deltaT {dt:.12g};',
                              control.read_text()))
    return template, env


def solve(template, env, case, mode, steps):
    kind, threads, *options = mode.split(':')
    shutil.copytree(template, case)
    env = dict(env, OMP_NUM_THREADS=threads)
    if kind == 'metal':
        env['VELA_METAL_PROFILE'] = '1'
    configure(case, kind == 'metal', dict(o.split('=', 1) for o in options))
    if kind == 'gamg':
        path = case/'system/fvSolution'
        text = path.read_text().replace('solver PCG; preconditioner GAMG; nVcycles 1;',
                                        'solver GAMG; smoother GaussSeidel;')
        path.write_text(text.replace('solver PBiCGStab; preconditioner DILU;',
                                     'solver smoothSolver; smoother symGaussSeidel;'))
    log = case.with_name(case.name+'.log')
    with log.open('w') as stream:
        start = time.perf_counter()
        subprocess.run(['./vela', '-case', case], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        wall = time.perf_counter()-start
    text = log.read_text()
    solves = re.findall(r'Solving for (\w+), .*?Final residual = ([^,]+), No Iterations (\d+)', text)
    if len(solves) != 4*steps or '\nEnd\n' not in text or not all(0 <= float(s[1]) <= 1e-9 for s in solves):
        raise ValueError(log)
    row = dict(wall_s=wall, loop_s=float(re.search(r'time steps? ([\d.]+) s', text)[1]),
               p_iterations=sum(int(s[2]) for s in solves if s[0] == 'p'),
               U_iterations=sum(int(s[2]) for s in solves if s[0] != 'p'),
               max_residual=max(float(s[1]) for s in solves),
               Co_max=max(map(float, re.findall(r'Courant Number mean: \S+ max: (\S+)', text))))
    for field, method in [('p', 'GAMGMetalPCG'), ('U', '(?:DILU)?MetalPBiCGStab')]:
        row[field+'_gpu_s'] = sum(map(float, re.findall(r'^MetalProfile '+method+r' .*?gpu_s=(\S+)', text, re.M)))
    return row


def main(root, side, steps, repeats, modes):
    template, env = setup(root, side, steps)
    out = None
    for trial in range(repeats):
        k = trial % len(modes)
        rows = {}
        for mode in modes[k:] + modes[:k]:
            case = root/f"{re.sub('[:=]', '_', mode)}_{trial}"
            rows[mode] = dict(cells=side**2, steps=steps, trial=trial, mode=mode,
                              **solve(template, env, case, mode, steps))
            if trial:
                shutil.rmtree(case)  # Repeats are deterministic; keep the logs and the first fields.
        for mode in modes:
            for name in ('U', 'p'):
                rows[mode][name+'_rel_L2'] = '' if trial else norm_difference(
                    root/f"{re.sub('[:=]', '_', modes[0])}_0", root/f"{re.sub('[:=]', '_', mode)}_0", name)
            if out is None:
                out = csv.DictWriter(sys.stdout, fieldnames=rows[mode].keys())
                out.writeheader()
            out.writerow(rows[mode])
        sys.stdout.flush()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), *map(int, sys.argv[2:5]), sys.argv[5:])
