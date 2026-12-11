"""Make a small, lossless MVTec hazelnut subset for the four-defect RSA pilot."""
import argparse
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile, ZIP_STORED


def source_index(source, stack):
    if source.is_dir():
        root = source / "hazelnut" if (source / "hazelnut").is_dir() else source
        files = {p.relative_to(root).as_posix(): p for p in root.rglob("*.png")}
        return files, lambda p: p.stat().st_size, lambda p: p.open("rb")

    archive = stack.enter_context(ZipFile(source))
    files = {}
    for entry in archive.infolist():
        parts = PurePosixPath(entry.filename.replace(chr(92), "/")).parts
        if len(parts) < 3 or not parts[-1].endswith(".png") or "__MACOSX" in parts:
            continue
        if len(parts) > 3 and parts[-4].lower() != "hazelnut":
            continue
        key = "/".join(parts[-3:])
        if key in files:
            raise ValueError(f"Duplicate path in input ZIP: {key}")
        files[key] = entry
    return files, lambda entry: entry.file_size, archive.open


def select_groups(files):
    def first(folder, count):
        names = sorted(k for k in files if str(PurePosixPath(k).parent) == folder)
        if len(names) < count:
            raise ValueError(f"{folder}: found {len(names)} PNGs, need {count}.")
        return names[:count]

    groups = [[k] for k in first("train/good", 20)]
    for defect in ("crack", "cut", "hole", "print"):
        for k in first(f"test/{defect}", 5):
            mask = f"ground_truth/{defect}/{PurePosixPath(k).stem}_mask.png"
            if mask not in files:
                raise ValueError(f"Missing mask for {k}: {mask}")
            groups.append([k, mask])
    return groups


def pack(source, output_parent, limit=450_000_000):
    with ExitStack() as stack:
        files, size, open_file = source_index(source, stack)
        groups = select_groups(files)
        # PNGs are already compressed. Storing them unchanged gives a predictable ZIP size.
        batches, batch, used = [], [], 256
        for group in groups:
            budget = sum(size(files[k]) + 512 + 2 * len(k.encode()) for k in group)
            if budget + 256 >= limit:
                raise ValueError(f"One image or matched pair exceeds the per-ZIP limit: {group}")
            if batch and used + budget >= limit:
                batches.append(batch)
                batch, used = [], 256
            batch.extend(group)
            used += budget
        if batch:
            batches.append(batch)
        out = output_parent / datetime.now().strftime("hazelnut_rsa_%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        for i, keys in enumerate(batches, 1):
            path = out / f"hazelnut_rsa_{i:02d}.zip"
            with ZipFile(path, "x", compression=ZIP_STORED) as dest:
                for k in keys:
                    with open_file(files[k]) as src, dest.open("hazelnut/" + k, "w") as dst:
                        copyfileobj(src, dst)
            if path.stat().st_size >= limit:
                raise RuntimeError(f"Output exceeded limit: {path}")
            with ZipFile(path) as check:
                corrupt = check.testzip()
                if corrupt:
                    raise RuntimeError(f"Corrupt output member: {corrupt}")
            print(f"{path.resolve()}  ({path.stat().st_size / 1e6:.1f} MB, {len(keys)} files)")
    print("Selected: 20 normal images, 20 anomalous images and 20 matching masks.")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to hazelnut folder or existing ZIP")
    parser.add_argument("--out", type=Path, default=Path.cwd(), help="Output parent directory")
    args = parser.parse_args()
    pack(args.source, args.out)
