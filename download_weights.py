"""Download and verify a paper checkpoint from the tagged GitHub release."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen

RELEASE = "https://github.com/falling-petals/CTHC/releases/download/v1.0.0/"


def fetch(directory, name, expected):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    if target.exists():
        checksum = hashlib.sha256()
        with target.open("rb") as existing:
            for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() == expected:
            print(f"Verified {target}")
            return
        raise ValueError(f"A different file already exists at {target}")
    with tempfile.NamedTemporaryFile(dir=directory, prefix=name+".", delete=False) as temporary:
        tmp = Path(temporary.name)
    try:
        checksum = hashlib.sha256()
        with urlopen(RELEASE + name, timeout=120) as source, tmp.open("wb") as handle:
            while chunk := source.read(1024*1024):
                checksum.update(chunk)
                handle.write(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        tmp.replace(target)
        print(f"Verified {target}")
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    manifest = Path(__file__).with_name("weights.sha256")
    items = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=[*items, "all"])
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()
    for name in (items if "all" in args.names else dict.fromkeys(args.names)):
        fetch(args.output, name, items[name])
