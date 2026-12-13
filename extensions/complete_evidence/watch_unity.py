"""Read Unity queue status and fetch the latest CSC592 QA pair. Ctrl+C stops polling."""
import argparse
from datetime import datetime
import json
import subprocess
from tempfile import TemporaryDirectory
import time

from pathlib import Path
from unity_job import ROOT, REMOTE

OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "StrictHostKeyChecking=yes"]
STATUS = f"""cd {REMOTE} || exit 1
squeue --me -h -n hippo-qa,hippo-qa2 -o '%i|%j|%T|%M|%R' || exit 1
echo ACCOUNTING
sacct -X -n -P -S now-7days -u "$USER" --name=hippo-qa,hippo-qa2 -o JobIDRaw,JobName,State,Elapsed,ExitCode,WorkDir || exit 1
"""


def latest(report, job=None):
    _, marker, history = report.partition("ACCOUNTING\n")
    if not marker:
        raise ValueError("Missing Slurm accounting output")
    jobs = {}
    for line in history.splitlines():
        fields = line.split("|")
        if len(fields) != 6 or fields[-1] != REMOTE or not fields[0].isascii() or not fields[0].isdigit():
            continue
        if fields[1] in ("hippo-qa", "hippo-qa2"):
            jobs[int(fields[0])] = fields[2].split()[0]
    if job is None:
        job = max(jobs, default=None)
    return job, jobs.get(job)


def download(job, folder):
    names = [f"{stage}-{job}.json" for stage in ("dense", "musique")]
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        for name in names:
            path = Path(tmp) / name
            subprocess.run(["scp", *OPTIONS, f"unity:{REMOTE}/.unity/current/results/{name}",
                            str(path)], check=True, timeout=300)
            data = json.loads(path.read_text(encoding="utf-8"))
            if (str(data["job"]) != str(job) or data["stage"] != name.split("-")[0]
                    or data["dataset"] != "musique" or len(data["predictions"]) != 1000):
                raise ValueError(f"Unexpected result in {name}")
        for name in names:
            (Path(tmp) / name).replace(folder / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, help="Track a specific QA job from the past seven days")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    status = ROOT / ".unity/queue.txt"
    status.parent.mkdir(exist_ok=True)
    job = args.job
    failures = 0
    while True:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        report = ""
        try:
            report = subprocess.run(["ssh", *OPTIONS, "unity", STATUS], timeout=45,
                                    capture_output=True, text=True, check=True).stdout
            job, state = latest(report, job)
            note = f"Tracking {job} {state}" if state else "No matching project job in accounting yet"
            if state == "COMPLETED":
                download(job, status.parent / "results")
                note += " — both files downloaded"
            failures = 0
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            failures += 1
            note = getattr(exc, "stderr", None) or str(exc)
            state = None
        message = f"{stamp}\n{report}\n{note}\n"
        status.write_text(message, encoding="utf-8")
        print(message, flush=True)
        if failures >= 3 or (failures and args.once):
            return 1
        if state == "COMPLETED" or args.once:
            return 0
        if state in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "DEADLINE"}:
            return 1
        time.sleep(120)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
