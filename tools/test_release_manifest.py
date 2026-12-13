import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import release_manifest as rm

SHA = "a" * 40


def folder(tmp_path):
    (tmp_path / "basalt-v1.2.3-linux-x64.tar.gz").write_bytes(b"abc")
    (tmp_path / "basalt-v1.2.3-windows-arm64.zip").write_bytes(b"")
    return tmp_path


def test_manifest_lists_every_asset_with_size_and_hash(tmp_path):
    m = rm.manifest("v1.2.3", SHA, folder(tmp_path), "13.0.2", {"windows-arm64": "13.5.0"}, 580)
    assert m["version"] == "1.2.3" and m["tag"] == "v1.2.3" and m["commit"] == SHA and m["min_driver"] == 580
    linux, win = m["assets"]
    assert linux["name"] == "basalt-v1.2.3-linux-x64.tar.gz" and linux["size"] == 3
    assert linux["sha256"] == hashlib.sha256(b"abc").hexdigest() and linux["cuda_version"] == "13.0.2"
    assert win["sha256"] == hashlib.sha256(b"").hexdigest() and win["cuda_version"] == "13.5.0"
    json.dumps(m)


@pytest.mark.parametrize("tag,commit", [("0.1.2", SHA), ("v1.2", SHA), ("v1.2.3", "abc")])
def test_bad_tag_or_commit(tmp_path, tag, commit):
    with pytest.raises(ValueError):
        rm.manifest(tag, commit, folder(tmp_path), "13.0.2", {}, 580)


def test_stray_file_and_unused_platform_and_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="no files"):
        rm.manifest("v1.2.3", SHA, tmp_path, "13.0.2", {}, 580)
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a release archive"):
        rm.manifest("v1.2.3", SHA, tmp_path, "13.0.2", {}, 580)
    (tmp_path / "notes.txt").unlink()
    with pytest.raises(ValueError, match="no archive"):
        rm.manifest("v1.2.3", SHA, folder(tmp_path), "13.0.2", {"linux-arm64": "13.0.2"}, 580)
