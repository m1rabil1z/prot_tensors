import argparse
import torch
from prot_tensors.builder import build_from_yaml


def main() -> None:
    parser = argparse.ArgumentParser(prog="prot-tensors")
    parser.add_argument("spec", help="Path to BoltzGen YAML specification")
    parser.add_argument("output", nargs="?", help="Optional output .pt path")
    args = parser.parse_args()

    tensors = build_from_yaml(args.spec)
    for k, v in tensors.items():
        print(f"{k}: shape={tuple(v.shape)} dtype={v.dtype}")

    if args.output:
        torch.save(tensors, args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()