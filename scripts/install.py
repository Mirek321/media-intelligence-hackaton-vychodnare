import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    if shutil.which("uv") is None:
        raise RuntimeError(
            "uv is not installed. Install uv first: https://docs.astral.sh/uv/getting-started/installation/"
        )

    print("Syncing dependencies ...")
    run(["uv", "sync", "--frozen"])

    print("Installing pre-commit hooks ...")
    run(["uvx", "pre-commit", "install"])

    print("Done.")


if __name__ == "__main__":
    main()
