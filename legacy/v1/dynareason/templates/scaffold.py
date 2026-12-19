"""Unified Pure-Functional Facade & CLI for DynaReason New-Model Scaffolds.

Zero classes; strictly <= 400 lines.
"""

import argparse
import json

from dynareason.templates.scaffold_path_a import scaffold_path_a_domain, validate_slug
from dynareason.templates.scaffold_path_b import scaffold_path_b_base


def main():
    ap = argparse.ArgumentParser(description="Scaffold a new DynaReason Path-A or Path-B model")
    ap.add_argument("--path", choices=("a", "b"), required=True, help="a=zero-training .dkw, b=new frozen core")
    ap.add_argument("--name", required=True, help="Lowercase slug for new domain or model family")
    ap.add_argument("--out-dir", required=True, help="Target output directory")
    args = ap.parse_args()
    res = (
        scaffold_path_a_domain(args.out_dir, args.name)
        if args.path == "a"
        else scaffold_path_b_base(args.out_dir, args.name)
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
