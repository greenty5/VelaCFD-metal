#!/usr/bin/env python3
# VelaCFD - GPU-native finite-volume CFD
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""Metal and CPU solves beyond the orthogonal cavity: graded 2D step, skewed 3D cavity, snappyHexMesh 3D flow.
Meshes (needs Docker with OpenFOAM): python3 -B metal_mesh_suite.py make CASES_DIR IMAGE [CASE...]
Runs, from the directory of a build with OpenMP and Metal: python3 -B ../tests/solvers/metal_mesh_suite.py run
    CASES_DIR FRESH_DIR REPEATS CASE[,CASE...] MODE... > results.csv
MODE is cpu:THREADS (GAMG-preconditioned PCG), gamg:THREADS (GAMG alone, on the CPU) or
metal:THREADS[:key=value...]. U is solved by PBiCGStab, with DILU on the CPU and the diagonal on Metal. Upper-case
keys are environment variables, U.key an entry of the velocity solver, others entries of the pressure solver, e.g.
metal:5:metalCoarseScale=1.3:U.preconditioner=DILU.
VELA=PATH runs another executable. SUITE_TIGHT=1 solves every system to 1e-9 with relTol 0.
The field differences refer to the first MODE, or to the U and p files in SUITE_REFERENCE, a directory name in which
{case} stands for the case, such as the fields kept by openfoam_mpi.py: fields/{case}_mix_12.
loop_s excludes the output of the final fields. A status of maxIter marks a solve that used all its iterations.
"""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HEAD = 'FoamFile { version 2.0; format ascii; class %s; object %s; }\n'
STEADY = ('ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }\n'
          'divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); '
          'div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n')
TRANSIENT = ('ddtSchemes { default Euler; } gradSchemes { default Gauss linear; }\n'
             'divSchemes { default none; div(phi,U) Gauss linear; div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n')
REST = ('laplacianSchemes { default Gauss linear %s; } interpolationSchemes { default linear; }\n'
        'snGradSchemes { default %s; }\n')
MAX_ITER = 20000
SIMPLE = ('SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }\n'
          'relaxationFactors { equations { U 0.9; ".*" 0.9; } }\n')


def write(path, cls, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEAD % (cls, path.name) + text)


def common(case, steady, steps, dt, nu, scheme):
    write(case/'system/controlDict', 'dictionary',
          f'application {"simpleFoam" if steady else "pimpleFoam"};\n'
          'startFrom startTime; startTime 0; stopAt endTime;\n'
          f'endTime {steps*dt:.12g}; deltaT {dt:.12g}; writeControl timeStep; writeInterval {steps};\n'
          'writeFormat ascii; writePrecision 10;\n')
    write(case/'system/fvSchemes', 'dictionary', (STEADY if steady else TRANSIENT) + REST % (scheme, scheme))
    write(case/'constant/transportProperties', 'dictionary', f'transportModel Newtonian; nu {nu};\n')
    write(case/'constant/turbulenceProperties', 'dictionary', 'simulationType laminar;\n')


def fields(case, velocity, pressure, others):
    for name, cls, dim, zero, bcs in [('U', 'volVectorField', '0 1 -1', '(0 0 0)', velocity),
                                      ('p', 'volScalarField', '0 2 -2', '0', pressure)]:
        body = ''.join(f'    {patch} {{ {bc} }}\n' for patch, bc in {**bcs, **others}.items())
        write(case/'0'/name, cls, f'dimensions [{dim} 0 0 0 0];\ninternalField uniform {zero};\n'
                                  f'boundaryField\n{{\n{body}}}\n')


def step(case, factor):
    """The pitzDaily tutorial, laminar, with factor times the cells in each direction."""
    common(case, True, 30, 1, 1e-3, 'corrected')
    write(case/'system/solution', 'dictionary', SIMPLE)
    wall = 'type noSlip;'
    fields(case, dict(inlet='type fixedValue; value uniform (10 0 0);', outlet='type zeroGradient;',
                      upperWall=wall, lowerWall=wall),
           dict(inlet='type zeroGradient;', outlet='type fixedValue; value uniform 0;',
                upperWall='type zeroGradient;', lowerWall='type zeroGradient;'), dict(frontAndBack='type empty;'))
    return ('cp $FOAM_TUTORIALS/incompressible/simpleFoam/pitzDaily/system/blockMeshDict system/; '
            "perl -pi -e 's/^(\\s*)\\((\\d+) (\\d+) 1\\)\\s*$/"
            f"sprintf(\"%s(%d %d 1)\\n\",$1,$2*{factor},$3*{factor})/e' "
            'system/blockMeshDict; blockMesh')


def skew(case, n):
    """Lid-driven cube sheared by 35 degrees, Re = 100."""
    common(case, False, 20, 0.03/n, 1e-3, 'corrected')
    write(case/'system/solution', 'dictionary',
          'PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; pRefCell 0; pRefValue 0; }\n')
    s = 0.0700208
    v = f'(0 0 0) (0.1 0 0) ({0.1+s} 0.1 0) ({s} 0.1 0) (0 0 0.1) (0.1 0 0.1) ({0.1+s} 0.1 0.1) ({s} 0.1 0.1)'
    write(case/'system/blockMeshDict', 'dictionary',
          f'vertices ({v});\nblocks (hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1));\n'
          'boundary ( lid { type wall; faces ((3 7 6 2)); }\n'
          ' walls { type wall; faces ((0 1 5 4) (0 4 7 3) (1 2 6 5) (0 3 2 1) (4 5 6 7)); } );\n')
    fields(case, dict(lid='type fixedValue; value uniform (1 0 0);', walls='type noSlip;'),
           dict(lid='type zeroGradient;', walls='type zeroGradient;'), {})
    return 'blockMesh'


def snappy(case, n):
    """Laminar duct flow past a sphere and a cylinder, castellated and snapped with two refinement levels."""
    common(case, True, 30, 1, 0.01, 'limited 0.5')
    write(case/'system/solution', 'dictionary', SIMPLE)
    write(case/'system/blockMeshDict', 'dictionary',
          'vertices ((-2 -1.5 -1.5) (5 -1.5 -1.5) (5 1.5 -1.5) (-2 1.5 -1.5) '
          '(-2 -1.5 1.5) (5 -1.5 1.5) (5 1.5 1.5) (-2 1.5 1.5));\n'
          f'blocks (hex (0 1 2 3 4 5 6 7) ({7*n} {3*n} {3*n}) simpleGrading (1 1 1));\n'
          'boundary ( inlet { type patch; faces ((0 4 7 3)); } outlet { type patch; faces ((1 2 6 5)); }\n'
          ' duct { type wall; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); } );\n')
    write(case/'system/snappyHexMeshDict', 'dictionary', '''
castellatedMesh true; snap true; addLayers false;
geometry { sphere { type searchableSphere; centre (0 0 0); radius 0.5; }
 rod { type searchableCylinder; point1 (1.8 -0.8 -0.9); point2 (1.8 0.8 0.9); radius 0.25; }
 wake { type searchableBox; min (-0.8 -0.9 -0.9); max (2.8 0.9 0.9); } }
castellatedMeshControls { maxLocalCells 5000000; maxGlobalCells 9000000; minRefinementCells 10; nCellsBetweenLevels 3;
 features (); refinementSurfaces { sphere { level (2 2); } rod { level (2 2); } } resolveFeatureAngle 30;
 refinementRegions { wake { mode inside; levels ((1 1)); } } locationInMesh (-1.513 0.417 0.313);
 allowFreeStandingZoneFaces true; }
snapControls { nSmoothPatch 3; tolerance 2; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10; }
addLayersControls { relativeSizes true; layers {} expansionRatio 1; finalLayerThickness 0.3; minThickness 0.1; nGrow 0;
 featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
 maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0;
 nLayerIter 50; }
meshQualityControls { maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13;
 minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01;
 minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }
mergeTolerance 1e-6;
''')
    wall = dict.fromkeys(['duct', 'sphere', 'rod'], 'type noSlip;')
    zero = dict.fromkeys(['inlet', 'duct', 'sphere', 'rod'], 'type zeroGradient;')
    fields(case, dict(inlet='type fixedValue; value uniform (1 0 0);', outlet='type zeroGradient;', **wall),
           dict(outlet='type fixedValue; value uniform 0;', **zero), {})
    return 'blockMesh && snappyHexMesh -overwrite && rm -f constant/polyMesh/*Level constant/polyMesh/surfaceIndex'


CASES = dict(step110k=(step, 3), step1m=(step, 9), skew262k=(skew, 64), skew1m=(skew, 100),
             snappy365k=(snappy, 13), snappy1m=(snappy, 18))


def make(root, image, names):
    for name in names or CASES:
        case = root/name
        case.mkdir(parents=True)
        build, size = CASES[name]
        command = build(case, size)
        solution = case/'system/solution'
        write(case/'system/fvSolution', 'dictionary', 'solvers {}\n')
        script = ('source $(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc | tail -1); '
                  f'cd /case && ({command}) > log.mesh 2>&1 && checkMesh > log.check 2>&1')
        subprocess.run(['docker', 'run', '--rm', '-v', f'{case}:/case', image, 'bash', '-c', script], check=True)
        # Keep the algorithm controls; run() adds the linear solvers.
        (case/'system/algorithm').write_text(solution.read_text().split('\n', 1)[1])
        solution.unlink()
        check = (case/'log.check').read_text()
        print(name, re.search(r'cells: +(\d+)', check)[1], re.search(r'non-orthogonality.*', check)[0],
              'Mesh OK' if 'Mesh OK' in check else 'checkMesh reports problems', flush=True)


def solution(case, kind, options):
    tight = os.environ.get('SUITE_TIGHT') == '1'
    p = 'tolerance 1e-9; relTol 0;' if tight else 'tolerance 1e-8; relTol 0.01;'
    u = 'tolerance 1e-9; relTol 0;' if tight else 'tolerance 1e-8; relTol 0.1;'
    entry = {'preconditioner': 'GAMG', 'nVcycles': '1',
             **{k: v for k, v in options.items() if not k.isupper() and k[:2] != 'U.'}}
    if entry['preconditioner'] != 'GAMG':
        entry = dict(preconditioner=entry['preconditioner'])
    keys = ' '.join(f'{k} {v};' for k, v in entry.items())
    m = 'Metal' if kind == 'metal' else ''
    velocity = {'solver': m+'PBiCGStab', 'preconditioner': 'DILU' if kind != 'metal' else 'diagonal',
                **{k[2:]: v for k, v in options.items() if k[:2] == 'U.'}}
    velocity = ' '.join(f'{k} {v};' for k, v in velocity.items())
    pressure = 'GAMG; smoother GaussSeidel;' if kind == 'gamg' else f'{m}PCG; {keys}'
    write(case/'system/fvSolution', 'dictionary',
          f'solvers\n{{\n    p {{ solver {pressure} {p} maxIter {MAX_ITER}; }}\n    pFinal {{ $p; relTol 0; }}\n'
          f'    U {{ {velocity} {u} maxIter {MAX_ITER}; }}\n'
          f'    UFinal {{ $U; relTol 0; }}\n}}\n'
          + (case/'system/algorithm').read_text())


def values(path):
    data = path.read_text().split('internalField', 1)[1]
    match = re.search(r'nonuniform\s+List<\w+>\s+\d+\s*\(', data)
    return list(map(float, data[match.end():].split(';', 1)[0].replace('(', ' ').replace(')', ' ').split()))


def latest(case):
    return max((d for d in case.iterdir() if re.fullmatch(r'[\d.e-]+', d.name)), key=lambda d: float(d.name))


def relative_l2(reference, fields, name, closed):
    """Relative L2 difference between two time directories. Closed domains leave the pressure level free."""
    a, b = values(reference/name), values(fields/name)
    x, y = (a[0], b[0]) if name == 'p' and closed else (0., 0.)
    return (sum(((u-x)-(v-y))**2 for u, v in zip(a, b))/sum((u-x)**2 for u in a))**0.5


def difference(reference, case, name):
    return relative_l2(reference, latest(case), name, 'pRefCell' in (case/'system/algorithm').read_text())


def solve(source, case, mode):
    kind, threads, *extra = mode.split(':')
    options = dict(item.split('=', 1) for item in extra)
    case.mkdir()
    for part in ('0', 'constant', 'system'):
        shutil.copytree(source/part, case/part, copy_function=os.link if part == 'constant' else shutil.copy2)
    solution(case, kind, options)
    env = dict(os.environ, OMP_NUM_THREADS=threads, VELA_SOLVER_SELECTION='exact', VELA_PCG_GAMG='0')
    if kind == 'metal':
        env.update({k: v for k, v in options.items() if k.isupper()}, VELA_METAL_PROFILE='1')
    log = case.with_name(case.name+'.log')
    with log.open('w') as stream:
        start = time.perf_counter()
        code = subprocess.run([options.get('VELA', './vela'), '-case', case], env=env, stdout=stream,
                              stderr=subprocess.STDOUT).returncode
        wall = time.perf_counter()-start
    text = log.read_text()
    solves = re.findall(r'Solving for (\w+), Initial residual = ([^,]+), Final residual = ([^,]+), No Iterations (\d+)',
                        text)
    ok = code == 0 and '\nEnd\n' in text
    loop = re.search(r'time steps? ([\d.]+) s|iterations? ([\d.]+) s', text)
    status = 'ok' if ok else (text.strip().splitlines() or [''])[-1][:80]
    if ok and any(int(s[3]) >= MAX_ITER for s in solves):
        status = 'maxIter'
    row = dict(status=status, wall_s=round(wall, 3),
               loop_s=float(next(filter(None, loop.groups()))) if loop else '',
               p_solves=sum(s[0] == 'p' for s in solves), p_iterations=sum(int(s[3]) for s in solves if s[0] == 'p'),
               U_iterations=sum(int(s[3]) for s in solves if s[0] != 'p'))
    for field, pattern in [('p', r'\w*MetalPCG'), ('U', r'\w*MetalPBiCGStab')]:
        stats = re.findall(r'^MetalProfile '+pattern+r' .*?dispatches=(\d+) .*?gpu_s=(\S+)', text, re.M)
        row[field+'_dispatches'] = sum(int(s[0]) for s in stats)
        row[field+'_gpu_s'] = round(sum(float(s[1]) for s in stats), 4)
    return row


def run(cases, root, repeats, names, modes):
    root.mkdir(parents=True)
    out = None
    for name in names:
        for trial in range(repeats):
            k = trial % len(modes)
            rows, dirs = {}, {}
            for mode in modes[k:] + modes[:k]:
                dirs[mode] = root/f"{name}_{re.sub('[:=/]', '_', mode)}_{trial}"
                rows[mode] = dict(case=name, trial=trial, mode=mode, **solve(cases/name, dirs[mode], mode))
            reference = os.environ.get('SUITE_REFERENCE')
            reference = Path(reference.format(case=name)) if reference else latest(dirs[modes[0]])
            for mode in modes:
                compare = not trial and rows[mode]['status'] == rows[modes[0]]['status'] == 'ok'
                for field in ('U', 'p'):
                    rows[mode][field+'_rel_L2'] = difference(reference, dirs[mode], field) if compare else ''
                if out is None:
                    out = csv.DictWriter(sys.stdout, fieldnames=rows[mode].keys())
                    out.writeheader()
                out.writerow(rows[mode])
            for case in dirs.values():
                shutil.rmtree(case)
            sys.stdout.flush()


if __name__ == '__main__':
    if sys.argv[1] == 'make':
        make(Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == 'run':
        run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), int(sys.argv[4]), sys.argv[5].split(','),
            sys.argv[6:])
    else:
        raise ValueError('expected make or run')
