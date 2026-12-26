import argparse
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Run a released WiFo-MiWorld checkpoint.')
    parser.add_argument('--model', choices=('wj', 'vs'), required=True)
    parser.add_argument('--data-dir', type=Path, required=True, help='Original benchmark directory containing test.pt shards')
    parser.add_argument('--output-dir', type=Path, required=True)
    args, extra = parser.parse_known_args()
    entry, backbone_arg = {
        'wj': ('eval_ss_dmoe_world.py', '--wajepa-backbone-path'),
        'vs': ('eval_world.py', '--vivim-backbone-path'),
    }[args.model]
    weights = root / 'weights'
    cmd = [sys.executable, str(root / args.model / entry), '--checkpoint', str(weights / f'{args.model}_model.pt'),
           backbone_arg, str(weights / f'{args.model}_backbone.pt'), '--vae-checkpoint', str(weights / 'vae.pt'),
           '--data-dir', str(args.data_dir.resolve()), '--output-dir', str(args.output_dir.resolve()), *extra]
    return subprocess.run(cmd, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
