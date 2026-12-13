"""Submit the reduced Unity job or collect a finished job for local scoring."""
import argparse
from pathlib import Path
from subprocess import run
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REMOTE = "/work/pi_csc592_uri_edu/nat_slade_uri_edu/CSC592-HippoRAG2-8dbd5c17af/repo"


def render():
    script = (ROOT / "unity/benchmark.sbatch").read_text(encoding="utf8")
    def change(old, new):
        nonlocal script
        if script.count(old) != 1:
            raise ValueError(f"Unexpected runner layout at {old}")
        script = script.replace(old, new)

    change("hippo-index", "hippo-qa2")
    change("--gpus=1", "--gpus=2\n#SBATCH -N 1")
    change("-C a100|h100|l40s|a40", "-C vram80&(a100|h100)")
    change("--mem=96G", "--mem=128G")
    change("08:00:00", "18:00:00")
    change("set -eo pipefail", "set -eo pipefail\nset -- qa")
    change("== 3 ]]", "== 2 ]]")
    # Reuse the existing index. Finishing the encoder process releases its CUDA context.
    change("port=$(python", '''helper="$base/cached_queries.py"
cache="$base/queries-$SLURM_JOB_ID.npz"
test -s outputs/musique/meta-llama_Llama-3.3-70B-Instruct_nvidia_NV-Embed-v2/graph.pickle
CUDA_VISIBLE_DEVICES="${gpu[0]}" python "$helper" encode "$cache" "$driver"
port=$(python''')
    change('export CUDA_VISIBLE_DEVICES="${gpu[2]}"', 'export CUDA_VISIBLE_DEVICES=""')
    change('python "$driver" sample\npython "$driver" dense\npython "$driver" musique',
           '''python "$helper" dense "$cache" "$driver"
python "$helper" musique "$cache" "$driver"''')
    return script


def collect(job):
    out = ROOT / ".unity/results"
    out.mkdir(parents=True, exist_ok=True)
    files = [f"{stage}-{job}.json" for stage in ("dense", "musique")]
    for file in files:
        run(["scp", f"unity:{REMOTE}/.unity/current/results/{file}", str(out / file)], check=True)
    run([sys.executable, str(HERE / "evaluate.py"), str(out / files[0]),
         "--hipporag", str(out / files[1])], check=True)


def submit(old):
    script = render()
    remote = f"cd {REMOTE} && "
    def ssh(cmd):
        return run(["ssh", "unity", remote + cmd], check=True, text=True,
                   stdout=-1).stdout.strip()

    if ssh("git rev-parse --short=7 HEAD") != "bf8b236":
        raise SystemExit("Unity checkout changed. Verify the runner before submitting.")
    if ssh(f'squeue -h -j {old} -u "$USER" -o "%T %j"') != "PENDING hippo-qa":
        raise SystemExit("The original job is no longer pending or has a different name.")
    run(["scp", str(HERE / "cached_queries.py"), f"unity:{REMOTE}/.unity/"], check=True)
    new = run(["ssh", "unity", remote + "sbatch --parsable --hold"],
              input=script.encode(), stdout=-1, check=True).stdout.decode().split(";")[0].strip()
    if not new.isdigit():
        raise SystemExit(f"Unexpected sbatch output {new!r}. Check squeue.")
    print(f"Two-GPU job {new} submitted on hold", flush=True)
    # Hold first, then verify. Never cancel the original or run two writers.
    try:
        ssh(f"scontrol hold {old}")
        state = ssh(f'squeue -h -j {old} -o "%T %Q"')
        if state.split() != ["PENDING", "0"]:
            raise RuntimeError(f"Original job changed state: {state}")
        ssh(f"scontrol release {new}")
    except Exception:
        print("Check squeue before releasing either job. Do not run both concurrently.")
        raise
    print(f"Released {new}. Original {old} remains on hold. Holding may reset queue priority.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--collect", type=int, metavar="JOB")
    actions.add_argument("--replace-pending", type=int, choices=[3113961],
                         help="Hold the original pending job (may lose priority) and release a two-GPU run")
    actions.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        print(render())
    elif args.collect:
        collect(args.collect)
    else:
        submit(args.replace_pending)
