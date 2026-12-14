"""Run the pipeline behind the paper's appendix tables at a chosen scale.

smoke    : seconds; checks that every stage executes
reduced  : minutes; small networks, short horizons, few morphologies
full     : the configuration of the paper (hours to days on one CPU core)
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALES = {
    "smoke": ["policy.d_h=8", "policy.layers=2", "policy.enc_hidden=8", "policy.dec_hidden=8", "policy.embed_hidden=8",
              "train.iterations=5", "train.n_ref=4", "train.contour_points=16", "train.mlmc.samples=[8,4,2]",
              "train.mlmc.morphs_per_level=2", "horizon=40", "eval.n_morphs=3"],
    "reduced": ["policy.d_h=32", "policy.layers=3", "policy.enc_hidden=32", "policy.dec_hidden=32",
                "policy.embed_hidden=16", "train.iterations=300", "train.n_ref=8", "train.contour_points=32",
                "train.mlmc.samples=[32,8,4]", "train.mlmc.morphs_per_level=4", "horizon=120", "eval.n_morphs=6"],
    "full": [],
}


def run(script: str, args, overrides):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", script)] + list(args)
    if overrides:
        cmd += ["--set"] + overrides
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", choices=list(SCALES), default="smoke")
    p.add_argument("--env", default="myriapod")
    p.add_argument("--output", default="runs/reproduce")
    args = p.parse_args()
    ov = SCALES[args.scale] + [f"env={args.env}"]
    out = os.path.join(args.output, args.env)
    ckpt = os.path.join(out, "final.npz")
    sizes = ["4", "8", "16", "32", "64"] if args.scale != "full" else ["4", "8", "16", "32", "64", "128", "256", "512"]
    ref = "128" if args.scale != "full" else "1024"
    run("train_graphon.py", ["--output", out], ov)
    run("compute_constants.py", ["--checkpoint", ckpt], ov)
    run("certify.py", ["--checkpoint", ckpt, "--n-ref", "4" if args.scale == "smoke" else "16", "--points", "32",
                       "--sizes"] + sizes, ov)
    run("run_scaling.py", ["--checkpoint", ckpt, "--sizes"] + sizes[:4] + ["--ref-size", ref, "--wiring-n", "32",
                                                                          "--degrees", "4", "8", "16"], ov)
    run("run_stability.py", ["--checkpoint", ckpt, "--n-refs", "4", "8", "--sizes"] + sizes[:4], ov)
    run("run_mlmc_study.py", ["--checkpoint", ckpt, "--levels", "2", "--samples", "16"], ov)
    run("run_robustness.py", ["--checkpoint", ckpt, "--sizes", "4", "8", "16", "--ref-size", "64"], ov)
    run("run_latency.py", ["--sizes", "16", "64", "--degrees", "8"], ov)


if __name__ == "__main__":
    main()
