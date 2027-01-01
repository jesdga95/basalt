import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import package_release as package
import release_manifest as rm

SHA = "a" * 40


@pytest.mark.parametrize("windows", [False, True])
def test_package_includes_bench_device_helper(tmp_path, windows):
    suffix = ".exe" if windows else ""
    (tmp_path / "bin").mkdir()
    for name in set(package.EXECUTABLES) | {"basalt-device"}:
        (tmp_path / "bin" / (name + suffix)).touch()
    for rel in package.FILES + package.TOOLS:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for tree in package.TREES:
        (tmp_path / tree).mkdir(parents=True, exist_ok=True)

    executables = {rel for _, rel, exe in package.members(tmp_path, windows) if exe}
    assert f"bin/basalt-bench{suffix}" in executables
    assert f"bin/basalt-device{suffix}" in executables


def test_container_image_ships_every_release_tree():
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", "")
    copied = {src for line in dockerfile.splitlines() if line.startswith("COPY --from=builder ") for src in line.split()[2:-1]}
    readable = dockerfile.split("chmod -R a+rX,go-w ")[1].split("&&")[0].split()
    trees = {tree.split("/")[0] for tree in package.TREES}
    assert {f"/opt/basalt/{tree}" for tree in trees} <= copied
    assert trees <= set(readable)


def folder(tmp_path):
    a, meta = tmp_path / "a", tmp_path / "meta"
    a.mkdir(); meta.mkdir()
    (a / "basalt-v1.2.3-linux-x64.tar.gz").write_bytes(b"abc")
    (a / "basalt-v1.2.3-windows-arm64.zip").write_bytes(b"")
    (meta / "linux-x64.json").write_text('{"cuda_version": "13.0.2"}')
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    return a, meta


def test_manifest_lists_every_asset_with_size_hash_and_toolkit(tmp_path):
    a, meta = folder(tmp_path)
    m = rm.manifest("v1.2.3", SHA, a, meta, 580)
    assert m["version"] == "1.2.3" and m["tag"] == "v1.2.3" and m["commit"] == SHA and m["min_driver"] == 580
    linux, win = m["assets"]
    assert linux["name"] == "basalt-v1.2.3-linux-x64.tar.gz" and linux["size"] == 3
    assert linux["sha256"] == hashlib.sha256(b"abc").hexdigest() and linux["cuda_version"] == "13.0.2"
    assert win["sha256"] == hashlib.sha256(b"").hexdigest() and win["cuda_version"] == "13.5.0"
    json.dumps(m)


@pytest.mark.parametrize("tag,commit", [("0.1.2", SHA), ("v1.2", SHA), ("v1.2.3", "abc")])
def test_bad_tag_or_commit(tmp_path, tag, commit):
    a, meta = folder(tmp_path)
    with pytest.raises(ValueError):
        rm.manifest(tag, commit, a, meta, 580)


def test_stray_file_missing_sidecar_and_empty_folder(tmp_path):
    a, meta = folder(tmp_path)
    (meta / "windows-arm64.json").unlink()
    with pytest.raises(ValueError, match="no.*toolkit"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    (a / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a release archive"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no files"):
        rm.manifest("v1.2.3", SHA, empty, meta, 580)


@pytest.mark.parametrize("platform", ["linux-x64", "linux-arm64", "windows-x64", "windows-arm64"])
def test_package_and_manifest_commands_agree_on_the_archive(tmp_path, monkeypatch, platform):
    import tarfile
    import zipfile

    (tmp_path / "CMakeLists.txt").write_text("project(basalt VERSION 1.2.3 LANGUAGES CXX)")
    source = tmp_path / "source"
    source.write_bytes(b"payload")
    out = tmp_path / "assets"
    windows = platform.startswith("windows")
    executable = "bin/basalt.exe" if windows else "bin/basalt"
    monkeypatch.setattr(package, "members", lambda root, win: [(source, executable, True), (source, "LICENSE", False)])
    monkeypatch.setattr(sys, "argv", ["package", "--tag", "v1.2.3", "--platform", platform,
                                     "--root", str(tmp_path), "--out", str(out)])
    assert package.main() == 0
    top = "basalt-v1.2.3-" + platform
    archive = out / (top + (".zip" if windows else ".tar.gz"))
    if windows:
        with zipfile.ZipFile(archive) as z:
            assert z.read(f"{top}/{executable}") == b"payload"
            assert z.read(f"{top}/LICENSE") == b"payload"
    else:
        with tarfile.open(archive) as t:
            assert t.getmember(f"{top}/{executable}").mode == 0o755
            assert t.getmember(f"{top}/LICENSE").mode == 0o644
            assert t.extractfile(f"{top}/{executable}").read() == b"payload"

    (tmp_path / f"{platform}.json").write_text('{"cuda_version": "13.0.2"}')
    driver, manifest = tmp_path / "driver", tmp_path / "release.json"
    driver.write_text("581\n")
    monkeypatch.setattr(sys, "argv", ["manifest", "--tag", "v1.2.3", "--commit", SHA, "--assets", str(out),
                                     "--meta", str(tmp_path), "--min-driver-file", str(driver), "--out", str(manifest)])
    assert rm.main() == 0
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["min_driver"] == 581 and doc["commit"] == SHA
    assert doc["assets"] == [{"name": archive.name, "platform": platform, "size": archive.stat().st_size,
                              "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "cuda_version": "13.0.2"}]
