import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from graphon_control.config import load_config, parse_overrides  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="YAML file merged over the defaults")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted overrides, e.g. train.lr=1e-3")
    p.add_argument("--output", default=None)
    return p


def resolve(args):
    cfg = load_config(args.config, parse_overrides(args.set))
    if args.output:
        cfg["output"] = args.output
    return cfg
