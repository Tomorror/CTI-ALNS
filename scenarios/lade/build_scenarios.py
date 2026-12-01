"""Build scenarios locally from separately obtained LaDe and road data."""
import argparse
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    os.environ['CTI_LADE_DATA'] = str(args.data_dir.resolve())
    os.environ['CTI_LADE_OUTPUT'] = str(args.output_dir.resolve())
    from prepare_lade import prepare
    prepare()

if __name__ == '__main__':
    main()
