"""Link the extracted public media into the SRCF-UAV data root."""
import argparse
import csv
from pathlib import Path
import zlib


def link(root, media, radar_only):
    with (root / "media_paths.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rel = Path(r["nuscenes_path"])
            if radar_only and rel.suffix != ".bin":
                continue
            path = Path(r["hf_archive_path"])
            if (rel.is_absolute() or path.is_absolute() or ".." in rel.parts + path.parts
                    or rel.parts[0] not in ("samples", "sweeps") or path.parts[0] != "processed_data"):
                raise ValueError(f"Invalid mapping for {rel}")
            src, dst = media / path, root / rel
            if src.stat().st_size != int(r["bytes"]) or zlib.crc32(src.read_bytes()) != int(r["crc32"], 16):
                raise ValueError(f"Media checksum mismatch for {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() and dst.resolve() == src.resolve():
                continue
            dst.symlink_to(src.absolute())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("media", type=Path, help="Directory containing processed_data/")
    parser.add_argument("--radar-only", action="store_true")
    args = parser.parse_args()
    link(args.root, args.media, args.radar_only)
