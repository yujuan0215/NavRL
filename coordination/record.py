"""Run benchmark/run.py unchanged, with coordination.trace recording installed.

Use through coordination/navrl_record.sh (same staging as scripts/navrl_benchmark.sh)
or coordination/launch.py --record. Requires --output-dir; traces go to
<output-dir>/traces/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'benchmark'), str(ROOT)]


def main():
    argv = sys.argv[1:]
    if '--output-dir' not in argv:
        raise SystemExit('recording requires --output-dir')
    output = Path(argv[argv.index('--output-dir') + 1])
    import run
    from coordination.trace import install
    install(output / 'traces')  # the folder is created only when the first episode is saved
    sys.argv = [str(ROOT / 'benchmark/run.py'), *argv]
    run.main()


if __name__ == '__main__':
    main()
