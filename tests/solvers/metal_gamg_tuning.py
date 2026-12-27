"""Run in build/metal: python3 -B ../../tests/solvers/metal_gamg_tuning.py short fresh_dir
Use 'long fresh_dir' for a 100-step run, 'compare ../../../metal_runs/dec28/sustain/opt fresh_dir/full' for comparison.
"""
import filecmp
from pathlib import Path
import re
import subprocess
import sys

from metal_cavity_compare import configure, difference, prepare
from metal_sustained import parse, write_csv


def solve(root, long):
    template, env = prepare(root, 1000, 100 if long else 3)
    path = template/'system/controlDict'
    end = '0.000100' if long else '0.000003'
    cfg = re.sub(r'endTime [\d.]+; deltaT [\d.]+;', 'endTime '+end+'; deltaT 0.000001;', path.read_text())
    path.write_text(cfg.replace('writeInterval 100;', 'writeInterval 10;'))
    env.pop('VELA_METAL_UNFUSED', None)
    env['VELA_METAL_PROFILE'] = '1'
    if long:
        template.rename(root/'full')
        template = root/'full'
    modes = [('1', True), ('1', False), ('1.75', True), ('1.75', False)]
    trials = [modes[-1]] if long else modes + modes[::-1]
    results = []
    for i, (omega, csr) in enumerate(trials):
        env.pop('VELA_METAL_GAMG_CSR', None)
        if csr:
            env['VELA_METAL_GAMG_CSR'] = '1'
        configure(template, 'GAMG', 'DILU', True, True, f'metalSmoother GaussSeidel; metalRelaxation {omega}; ')
        log = root/('full.log' if long else f'run{i}.log')
        with log.open('w') as stream:
            subprocess.run(['/usr/bin/time', '-l', './vela', '-case', template], env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        if long:
            return
        text = log.read_text()
        pressure = [dict(item.split('=') for item in line.split()) for line in
                    re.findall(r'^MetalProfile GAMGMetalPCG (.+)$', text, re.M)]
        residuals = re.findall(r'Final residual = (\S+),', text)
        if (len(pressure) != 6 or len(residuals) != 12 or '\nEnd\n' not in text
                or not all(0 <= float(v) <= 1e-9 for v in residuals)):
            raise ValueError(log)
        for f in ('U', 'p'):
            saved = root/f'{omega}_{f}'
            current = template/'3e-06'/f
            if saved.exists() and not filecmp.cmp(saved, current, shallow=False):
                raise ValueError((log, f))
            if not saved.exists():
                saved.write_bytes(current.read_bytes())
        row = dict(run=i, omega=omega, layout='CSR' if csr else 'stencil',
                   real_s=float(re.search(r'([\d.]+) real ', text)[1]),
                   regular_rows=int(re.search(r'regularRows=(\d+)', text)[1]))
        for key in ('iterations', 'precon', 'gpu_s'):
            row['p_'+key] = sum((float if key == 'gpu_s' else int)(r[key]) for r in pressure)
        results.append(row)
    write_csv(root/'short.csv', results)


def compare(old, new):
    a, at = parse(old.parent, old.name)
    b, bt = parse(new.parent, new.name)
    rows = []
    for end in range(10, 101, 10):
        row = dict(step=end)
        for key in ('p_iterations', 'p_precon', 'p_gpu_s'):
            for label, data in [('old', a), ('new', b)]:
                row[label+'_'+key] = sum(s[key] for s in data[end-10:end])
        for name in ('U', 'p'):
            row[name+'_rel_L2'] = difference(old, new, end, name, 1000000)
        rows.append(row)
    write_csv(new.parent/'summary.csv', [at, bt])
    write_csv(new.parent/'windows.csv', rows)
    write_csv(new.parent/'steps.csv', a+b)


if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        compare(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] in ('short', 'long'):
        solve(Path(sys.argv[2]).resolve(), sys.argv[1] == 'long')
    else:
        raise ValueError('expected short, long or compare')
