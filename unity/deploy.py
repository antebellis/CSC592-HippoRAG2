"""Send committed main to Unity without requiring GitHub credentials on the cluster."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def deploy(group):
    if not group:
        groups = [g for g in output("ssh", "unity", "id -Gn").split() if g.startswith("pi_")]
        if len(groups) != 1:
            raise SystemExit("Pass one Unity work group as an argument. Found: " + " ".join(groups))
        group = groups[0]
    if not re.fullmatch(r"pi_[A-Za-z0-9_.-]+", group):
        raise SystemExit("Expected a pi_ group name")
    sha = output("git", "rev-parse", "refs/heads/main")
    if output("git", "status", "--porcelain", "--", "unity"):
        raise SystemExit("Commit Unity setup changes before deploying.")
    if output("git", "rev-parse", "HEAD") != sha:
        raise SystemExit("Check out main first.")
    dest = f'/work/{group}/$USER/CSC592-HippoRAG2-{sha[:10]}'
    # Stream the bundle over SSH. Never replace an existing run.
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "main.bundle"
        subprocess.run(["git", "bundle", "create", str(bundle), "refs/heads/main"],
                       cwd=ROOT, check=True)
        subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True)
        command = f"""set -eu
umask 077
dir="{dest}"
test -d /work/{group}
mkdir -p "/work/{group}/$USER"
mkdir "$dir"
cd "$dir"
pwd
cat > main.bundle
git clone -b main main.bundle repo
cd repo
test "$(git rev-parse HEAD)" = "{sha}"
git remote set-url origin https://github.com/antebellis/CSC592-HippoRAG2.git
bash unity/start.sh
"""
        with bundle.open("rb") as stream:
            subprocess.run(["ssh", "-T", "unity", command], stdin=stream, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?")
    deploy(parser.parse_args().group)
