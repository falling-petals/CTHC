"""Extract the 320 listed MassMIND frames and convert class 3 to a binary mask."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def members(archive, ids):
    names = {}
    for member in archive.namelist():
        path = Path(member)
        if path.suffix.lower() == ".png" and path.stem in ids:
            if path.stem in names:
                raise ValueError(f"Repeated archive member for {path.stem}")
            names[path.stem] = member
    if set(names) != ids:
        raise ValueError(f"Missing {len(ids-set(names))} roster entries in {archive.filename}")
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--masks-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = set((Path(__file__).parent/"rosters/MassMIND320.txt").read_text().split())
    with ZipFile(args.images_zip) as iz, ZipFile(args.masks_zip) as mz:
        images, masks = members(iz,ids), members(mz,ids)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/"images").mkdir()
        (args.output/"masks").mkdir()
        for key in sorted(ids):
            (args.output/"images"/(key+".png")).write_bytes(iz.read(images[key]))
            with Image.open(BytesIO(mz.read(masks[key]))) as mask:
                if mask.mode != "L" or mask.size != (640,512):
                    raise ValueError(f"Unexpected annotation format for {key}")
                Image.fromarray((np.asarray(mask)==3).astype(np.uint8)).save(args.output/"masks"/(key+".png"))
