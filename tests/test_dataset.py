from collections import Counter
from zipfile import ZipFile

from PIL import Image, ImageDraw
import pytest

from src.dataset import (
    Sample, assert_disjoint, discover_iam, extract_iam_archive, load_manifest, prepare_manifest,
    split_by_writer,
)


def word(root, id_, width):
    picture = Image.new("RGB", (40, 25), "white")
    ImageDraw.Draw(picture).rectangle((2, 2, width, 10), fill="black")
    picture.save(root / f"{id_}.png")


def test_parsing_writer_groups_and_duplicates(tmp_path):
    (tmp_path / "forms.txt").write_text("a01-000u 01\na01-001 2\na01-002 03\na01-003 1\n"
                                       "a01-004 04\na01-005 04\n")
    (tmp_path / "words.txt").write_text(
        "# comment\na01-000u-00-00 ok 0 0 0 10 10 NN hill\n"
        "a01-001-00-00 ok 0 0 0 10 10 NN barn\n"
        "a01-002-00-00 ok 0 0 0 10 10 NN wool\n"
        "a01-003-00-00 err 0 0 0 10 10 NN invalid\n"
        "a01-004-00-00 ok 0 0 0 10 10 NN hill\n"
        "a01-005-00-00 ok 0 0 0 10 10 NN corrupt\n")
    for id_, width in [("a01-000u", 20), ("a01-001", 21), ("a01-002", 22), ("a01-004", 20)]:
        word(tmp_path, f"{id_}-00-00", width)
    (tmp_path / "a01-005-00-00.png").write_bytes(b"broken")
    rows, invalid = discover_iam(tmp_path)
    assert rows[0].writer == "1"
    prepared = prepare_manifest(tmp_path, rows, invalid, "iam", 342)
    assert prepared["invalid"] == {"corrupt_or_blank": 1, "duplicate_images": 1, "segmentation_excluded": 1}
    manifest, splits = load_manifest(tmp_path)
    assert manifest["signature"] == prepared["signature"]
    assert sum(len(rows) for rows in splits.values()) == 3
    assert_disjoint(splits)


def test_leakage_detection():
    rows = [Sample(str(i), str(i), "a", str(i // 2), str(i)) for i in range(20)]
    first = split_by_writer(rows, 8)
    assert first == split_by_writer(list(reversed(rows)), 8)
    assert_disjoint(first)
    first["test"].append(first["train"][0])
    with pytest.raises(ValueError, match="writer"):
        assert_disjoint(first)


def test_missing_dataset_and_archive_paths(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest"):
        load_manifest(tmp_path)
    with pytest.raises(FileNotFoundError, match="forms"):
        discover_iam(tmp_path)
    archive = tmp_path / "example.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("ascii/forms.txt", "a01-000 1")
        bundle.writestr("../../unrelated.txt", "ignored")
    extract_iam_archive(archive, tmp_path / "import")
    assert (tmp_path / "import/forms.txt").is_file()
    assert not (tmp_path / "unrelated.txt").exists()


def test_label_conflict_excludes_entire_duplicate(tmp_path):
    word(tmp_path, "a", 20)
    word(tmp_path, "b", 20)
    from src.dataset import validate_samples

    invalid = Counter()
    rows = [Sample("a", "a.png", "a", "1"), Sample("b", "b.png", "b", "2")]
    assert validate_samples(tmp_path, rows, invalid) == []
    assert invalid["conflicting_duplicates"] == 2
