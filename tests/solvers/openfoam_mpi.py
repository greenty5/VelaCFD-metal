"""Time OpenFOAM itself with MPI on the cases of metal_mesh_suite.py, with the same tolerances.
python3 -B openfoam_mpi.py CASES_DIR IMAGE REPEATS CASE[,CASE...] MODE... > results.csv
IMAGE is a Docker image with OpenFOAM, or "native" when its environment is loaded. MODE is gamg:RANKS (GAMG for p,
symGaussSeidel for U), mix:RANKS (GAMG and DILU-PBiCGStab), pcg:RANKS (GAMG-PCG and DILU-PBiCGStab, as the Metal
suite) or sym:RANKS (as pcg with symmetric smoothing). On closed domains with tight tolerances GAMG-PCG may stall. SUITE_TIGHT=1 solves to 1e-9 with relTol 0. SUITE_FIELDS=DIR keeps the final fields.
wall_s covers mpirun from launch to exit, loop_s the time loop with the final output, neither the decomposition.
"""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HEAD = 'FoamFile { version 2.0; format ascii; class dictionary; object %s; }\n'


def configure(case, mode, ranks):
    tight = os.environ.get('SUITE_TIGHT') == '1'
    p = 'tolerance 1e-9; relTol 0;' if tight else 'tolerance 1e-8; relTol 0.01;'
    u = 'tolerance 1e-9; relTol 0;' if tight else 'tolerance 1e-8; relTol 0.1;'
    gamg = 'smoother GaussSeidel; nVcycles 1;'
    if mode == 'sym':
        gamg = 'smoother symGaussSeidel; nPreSweeps 1; nPostSweeps 1; nVcycles 1;'
    solver = f'PCG; preconditioner {{ preconditioner GAMG; {gamg} {p} }}' if mode in ('pcg', 'sym') else f'GAMG; {gamg}'
    velocity = ('smoothSolver; smoother symGaussSeidel;' if mode == 'gamg' else 'PBiCGStab; preconditioner DILU;')
    (case/'system/fvSolution').write_text(
        HEAD % 'fvSolution' + f'solvers\n{{\n    p {{ solver {solver} {p} maxIter 20000; }}\n'
        f'    pFinal {{ $p; relTol 0; }}\n    U {{ solver {velocity} {u} maxIter 20000; }}\n'
        '    UFinal { $U; relTol 0; }\n}\n' + (case/'system/algorithm').read_text())
    (case/'system/decomposeParDict').write_text(
        HEAD % 'decomposeParDict' + f'numberOfSubdomains {ranks}; method scotch;\n')


def solve(source, mode, trial):
    """Runs where OpenFOAM is available. Returns one result row."""
    method, ranks = mode.split(':')
    with tempfile.TemporaryDirectory() as tmp:
        case = Path(tmp)/'case'
        shutil.copytree(source, case)
        configure(case, method, ranks)
        app = re.search(r'application (\w+)', (case/'system/controlDict').read_text())[1]
        command = [app]
        if ranks != '1':
            subprocess.run(['decomposePar', '-case', case], check=True, stdout=subprocess.DEVNULL)
            command = ['mpirun', '-np', ranks, app, '-parallel']
        start = time.perf_counter()
        first = last = None
        text = []
        with subprocess.Popen([*command, '-case', str(case)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as process:
            for line in process.stdout:
                text.append(line)
                if line.startswith('Starting time loop'):
                    first = time.perf_counter()
                elif line.startswith('ExecutionTime'):
                    last = time.perf_counter()
        wall = time.perf_counter()-start
        text = ''.join(text)
        solves = re.findall(r'Solving for (\w+), .*?Final residual = ([^,]+), No Iterations (\d+)', text)
        ok = process.returncode == 0 and '\nEnd\n' in text
        fields = os.environ.get('SUITE_FIELDS')
        if ok and fields:
            if ranks != '1':
                subprocess.run(['reconstructPar', '-latestTime', '-case', case], check=True, stdout=subprocess.DEVNULL)
            final = max((d for d in case.iterdir() if re.fullmatch(r'[\d.e-]+', d.name)), key=lambda d: float(d.name))
            target = Path(fields)/f'{source.name}_{method}_{ranks}'
            target.mkdir(parents=True, exist_ok=True)
            for name in ('U', 'p'):
                shutil.copy(final/name, target/name)
        return dict(case=source.name, trial=trial, mode=mode,
                    status='ok' if ok else text.strip()[-80:].replace('\n', ' '),
                    wall_s=round(wall, 3), loop_s=round(last-first, 3) if ok else '',
                    p_iterations=sum(int(s[2]) for s in solves if s[0] == 'p'),
                    U_iterations=sum(int(s[2]) for s in solves if s[0] != 'p'))


def main(cases, image, repeats, names, modes):
    if image != 'native':
        script = Path(__file__).resolve()
        command = ['docker', 'run', '--rm', '-v', f'{cases}:/cases:ro', '-v', f'{script.parent}:/scripts:ro',
                   '--shm-size=2g', '-e', 'SUITE_TIGHT', '-e', 'PYTHONDONTWRITEBYTECODE=1']
        if fields := os.environ.get('SUITE_FIELDS'):
            Path(fields).mkdir(parents=True, exist_ok=True)
            command += ['-v', f'{Path(fields).resolve()}:/fields', '-e', 'SUITE_FIELDS=/fields']
        shell = ('source $(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc | tail -1); '
                 f'exec python3 /scripts/{script.name} /cases native {repeats} {",".join(names)} {" ".join(modes)}')
        sys.exit(subprocess.run([*command, image, 'bash', '-c', shell]).returncode)
    out = None
    for name in names:
        for trial in range(repeats):
            k = trial % len(modes)
            for mode in modes[k:] + modes[:k]:
                row = solve(cases/name, mode, trial)
                if out is None:
                    out = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                    out.writeheader()
                out.writerow(row)
                sys.stdout.flush()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5:])
