import subprocess
import sys

PYTHON = r'.\.env\Scripts\python'
DATASETS = ['gisette', 'mnist']
PARTIES = [10, 20, 30, 40, 50]

failed = []
for dataset in DATASETS:
    for p in PARTIES:
        cmd = [
            PYTHON,
            'src/preprocess/FuzzySplitter.py',
            '-d', f'{dataset}.libsvm',
            '-p', str(p),
            '-kd', '4',
            '-ns', '0.05',
        ]
        print(f'Running: {dataset} p={p}', flush=True)
        result = subprocess.run(cmd, cwd='.')
        if result.returncode == 0:
            print(f'[OK]   {dataset} p={p}', flush=True)
        else:
            print(f'[FAIL] {dataset} p={p} (exit {result.returncode})', flush=True)
            failed.append((dataset, p))

if failed:
    print('Failed splits:', failed)
    sys.exit(1)
print('All splits done.')
