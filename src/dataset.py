from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tarfile
import tempfile
from zipfile import ZipFile

import cv2
import numpy as np

from .config import SPLITS
from .preprocessing import ink_region, load_image

WORD_ID = re.compile(r"[a-z]\d{2}-\d+[a-z]?-\d+-\d+", re.I)
FORM_ID = re.compile(r"[a-z]\d{2}-\d+[a-z]?", re.I)


@dataclass(frozen=True)
class Sample:
    id: str
    path: str
    label: str
    writer: str
    fingerprint: str = ""


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     delete=False) as temporary:
        json.dump(value, temporary, indent=2, ensure_ascii=False)
        tmp_path = Path(temporary.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_iam_archive(archive, destination):
    """Import just the word PNGs and the two named IAM metadata files."""
    def import_member(name, stream):
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        stem, suffix = os.path.splitext(base)
        if base in {"forms.txt", "words.txt"}:
            target = destination / base
        elif suffix.lower() == ".png" and WORD_ID.fullmatch(stem):
            target = destination / "words" / stem.split("-")[0] / "-".join(
                stem.split("-")[:2]) / f"{stem}.png"
        else:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            saved = target.read_bytes()
            if stream.read(len(saved) + 1) != saved:
                raise ValueError(f"Conflicting archive entries for {base}.")
            return
        with target.open("xb") as output:
            shutil.copyfileobj(stream, output)

    if archive.suffix.lower() == ".zip":
        with ZipFile(archive) as bundle:
            for member in bundle.infolist():
                if not member.is_dir():
                    with bundle.open(member) as stream:
                        import_member(member.filename, stream)
    else:
        with tarfile.open(archive, "r|*") as bundle:
            for member in bundle:
                if member.isfile():
                    with bundle.extractfile(member) as stream:
                        import_member(member.name, stream)


def annotation_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def discover_iam(root):
    if not root.is_dir():
        raise FileNotFoundError(f"IAM directory is missing: {root}")
    metadata = {}
    for name in ("forms.txt", "words.txt"):
        matches = sorted(root.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Place IAM {name} in {root}, or supply its archive.")
        if any(match.read_bytes() != matches[0].read_bytes() for match in matches[1:]):
            raise ValueError(f"Conflicting copies of {name}.")
        metadata[name] = matches[0]
    writers = {}
    invalid = Counter()
    for line in annotation_rows(metadata["forms.txt"]):
        fields = line.split()
        if len(fields) < 2 or not FORM_ID.fullmatch(fields[0]) or not fields[1].isdigit():
            invalid["malformed_forms"] += 1
            continue
        form, writer = fields[:2]
        writer = str(int(writer))
        if form in writers and writers[form] != writer:
            raise ValueError(f"Conflicting writer IDs for form {form}.")
        writers[form] = writer

    images = defaultdict(list)
    for path in root.rglob("*.png"):
        if WORD_ID.fullmatch(path.stem):
            images[path.stem].append(path)
    if not images:
        raise FileNotFoundError(f"No IAM word PNGs found in {root}.")
    candidates = []
    for line in annotation_rows(metadata["words.txt"]):
        fields = line.split(maxsplit=8)
        if len(fields) != 9 or not WORD_ID.fullmatch(fields[0]):
            invalid["malformed_annotations"] += 1
            continue
        id_, status, *_, label = fields
        if status != "ok":
            invalid["segmentation_excluded"] += 1
            continue
        if not label.isprintable() or any(c.isspace() for c in label):
            invalid["invalid_label"] += 1
            continue
        writer = writers.get(id_.rsplit("-", 2)[0])
        paths = images.get(id_)
        if writer is None:
            invalid["missing_writer"] += 1
        elif not paths:
            invalid["missing_image"] += 1
        elif len(paths) > 1 and any(p.read_bytes() != paths[0].read_bytes() for p in paths[1:]):
            invalid["ambiguous_image"] += 1
        else:
            candidates.append(Sample(id_, str(sorted(paths)[0].relative_to(root)), label, writer))
    return candidates, invalid


def image_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, ink = ink_region(gray)
    return hashlib.sha256(np.asarray(ink.shape, dtype="<i4").tobytes() + ink.tobytes()).hexdigest()


def validate_samples(root, candidates, invalid):
    hashes = defaultdict(list)
    ids = defaultdict(list)
    for sample in candidates:
        ids[sample.id].append(sample)
    for group in ids.values():
        if len(set(group)) > 1:
            invalid["conflicting_annotations"] += len(group)
            continue
        invalid["repeated_annotation"] += len(group) - 1
        sample = group[0]
        try:
            fingerprint = image_hash(load_image(root / sample.path))
        except (ValueError, OSError):
            invalid["corrupt_or_blank"] += 1
            continue
        hashes[fingerprint].append(Sample(sample.id, sample.path, sample.label, sample.writer,
                                          fingerprint))
    valid = []
    for group in hashes.values():
        if len({sample.label for sample in group}) > 1:
            invalid["conflicting_duplicates"] += len(group)
            continue
        invalid["duplicate_images"] += len(group) - 1
        valid.append(min(group, key=lambda sample: sample.id))
    return valid


def split_by_writer(samples, seed):
    grouped = defaultdict(list)
    for sample in sorted(samples, key=lambda item: item.id):
        grouped[sample.writer].append(sample)
    writers = sorted(grouped)
    if len(writers) < 3:
        raise ValueError("At least three distinct writers or synthetic font families are required.")
    random.Random(seed).shuffle(writers)
    holdout = max(1, round(len(writers) * 0.15))
    writer_sets = (writers[:-2 * holdout], writers[-2 * holdout:-holdout], writers[-holdout:])
    return {name: [item for writer in keys for item in grouped[writer]]
            for name, keys in zip(SPLITS, writer_sets)}


def assert_disjoint(splits):
    for key in ("writer", "fingerprint", "id", "path"):
        seen = set()
        for split in SPLITS:
            current = {getattr(sample, key) for sample in splits[split]} - {""}
            if seen & current:
                raise ValueError(f"Data leakage across partitions via {key}.")
            seen.update(current)


def prepare_manifest(root, candidates, invalid, kind, seed):
    valid = validate_samples(root, candidates, invalid)
    splits = split_by_writer(valid, seed)
    assert_disjoint(splits)
    serialized = {key: [asdict(sample) for sample in splits[key]] for key in SPLITS}
    signature = hashlib.sha256(json.dumps(
        {"kind": kind, "seed": seed, "splits": serialized}, sort_keys=True,
        ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest = {
        "kind": kind, "seed": seed, "root": str(root.resolve()), "signature": signature,
        "invalid": {key: count for key, count in sorted(invalid.items()) if count},
        "splits": serialized,
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def load_manifest(root):
    path = Path(root) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No dataset manifest at {path}. Run scripts.setup_dataset first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["root"] = str(path.parent.resolve())
    splits = {name: [Sample(**sample) for sample in manifest["splits"][name]] for name in SPLITS}
    assert_disjoint(splits)
    return manifest, splits


def select_split(samples, limit, seed):
    if limit is None or len(samples) <= limit:
        return samples
    return random.Random(seed).sample(samples, limit)


def statistics(manifest, splits):
    samples = [sample for partition in splits.values() for sample in partition]
    return {
        "kind": manifest["kind"],
        "total": len(samples),
        "writers": len({s.writer for s in samples}),
        "splits": {name: {"samples": len(partition),
                          "writers": len({s.writer for s in partition})}
                   for name, partition in splits.items()},
        "characters": dict(sorted(Counter("".join(s.label for s in samples)).items())),
        "word_lengths": dict(sorted(Counter(len(s.label) for s in samples).items())),
        "invalid": manifest["invalid"],
    }
