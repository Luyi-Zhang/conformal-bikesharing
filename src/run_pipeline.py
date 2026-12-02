"""Reproduce verified stages; test outcome evaluation requires explicit flag."""
import argparse
import subprocess
import sys
from pathlib import Path

def call(*args):
    subprocess.run([sys.executable,*args],check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=("all","tests","quantiles","rank","simulation","empirical","figures","report"),default="all")
    p.add_argument("--smoke",action="store_true",help="fast synthetic check; does not inspect London test outcomes")
    p.add_argument("--allow-retrospective-test",action="store_true",help="explicitly reproduce the previously evaluated London stream")
    args=p.parse_args()
    if args.stage in ("all","empirical") and not args.smoke and not args.allow_retrospective_test:
        p.error("empirical evaluation is retrospective; pass --allow-retrospective-test")
    if not Path("configs/research_protocol.json").is_file():p.error("run from repository root")
    if args.stage in ("all","tests"):call("-m","unittest","discover","-s","tests","-v")
    if args.smoke:
        if args.stage in ("all","simulation"):call("-m","src.run_simulations","--smoke","--seed","999")
        print("Smoke complete; empirical labels were not evaluated.")
        return
    if args.stage in ("all","quantiles"):call("-m","src.run_quantiles")
    if args.stage in ("all","rank"):call("-m","src.run_rank_checks")
    if args.stage in ("all","simulation"):
        call("-m","src.run_simulations")
        call("-m","src.simulation_trajectories")
    if args.stage in ("all","empirical"):call("-m","src.run_empirical")
    if args.stage in ("all","figures"):call("-m","src.plot_results")
    if args.stage in ("all","report"):call("-m","src.build_report")

if __name__=="__main__":main()
