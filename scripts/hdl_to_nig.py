from pathlib import Path
import argparse

from dgd.utils.hdl import *

REPO_ROOT = Path(__file__).resolve().parents[1]
ABC_PATH = REPO_ROOT / "libs" / "abc" / "abc"
AIGTOAIG_PATH = REPO_ROOT / "libs" / "aiger" / "aigtoaig"

def parse_args():
    parser = argparse.ArgumentParser(description="Convert a Verilog file to unoptimized NIG.")
    parser.add_argument("verilog_file", type=Path, help="Path to the input Verilog file")
    parser.add_argument("output_folder_name", type=Path, help="Output directory for the NIG")
    return parser.parse_args()

def main():
    args = parse_args()

    nig_path = verilog_to_nig(
        input_filename=args.verilog_file,
        output_folder=args.output_folder_name,
        abc_path=ABC_PATH,
        aigtoaig_path=AIGTOAIG_PATH,
    )

    print(f"NIG written to: {nig_path}")

if __name__ == "__main__":
    main()
