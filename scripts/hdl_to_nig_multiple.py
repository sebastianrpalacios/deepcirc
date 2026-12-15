from pathlib import Path
import argparse
from tqdm import tqdm

from dgd.utils.hdl import verilog_to_nig

REPO_ROOT = Path(__file__).resolve().parents[1]
ABC_PATH = REPO_ROOT / "libs" / "abc" / "abc"
AIGTOAIG_PATH = REPO_ROOT / "libs" / "aiger" / "aigtoaig"

def parse_args():
    p = argparse.ArgumentParser(description="Convert all Verilog files in a directory to unoptimized NIG.")
    p.add_argument("verilog_dir", type=Path, help="Directory containing Verilog files (*.v, *.sv, *.verilog)")
    p.add_argument("output_dir", type=Path, help="Output directory for the NIG files")
    return p.parse_args()

def main():
    args = parse_args()

    assert args.verilog_dir.exists(), f"Verilog dir not found: {args.verilog_dir}"
    assert ABC_PATH.exists(), f"ABC binary not found: {ABC_PATH}"
    assert AIGTOAIG_PATH.exists(), f"aigtoaig binary not found: {AIGTOAIG_PATH}"

    args.output_dir.mkdir(parents=True, exist_ok=True)

    verilog_files = sorted(
        list(args.verilog_dir.glob("*.v")) +
        list(args.verilog_dir.glob("*.sv")) +
        list(args.verilog_dir.glob("*.verilog"))
    )

    print(f"Found {len(verilog_files)} Verilog files in:\n  {args.verilog_dir}")
    print(f"Writing NIG outputs to:\n  {args.output_dir}")

    converted = []
    failed = []

    for vf in tqdm(verilog_files, desc="Converting"):
        try:
            nig_path = verilog_to_nig(
                input_filename=vf,
                output_folder=args.output_dir,
                abc_path=ABC_PATH,
                aigtoaig_path=AIGTOAIG_PATH,
            )
            converted.append((vf, Path(nig_path)))
        except Exception as e:
            failed.append((vf, repr(e)))

    print(f"\nDone. Converted: {len(converted)} | Failed: {len(failed)}")

    for src, out in converted[:10]:
        print(f"{src.name}  ->  {out}")

    if failed:
        print("\nFailures (first 10):")
        for src, err in failed[:10]:
            print(f"{src.name}: {err}")

if __name__ == "__main__":
    main()
