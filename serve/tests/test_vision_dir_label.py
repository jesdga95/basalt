"""The vision scratch dir: its Low mandatory label, its private DACL, the mkdtemp fallback, the gate that labels it
Low only for a Low encoder, and that a genuinely Low-integrity encoder can write the .sve it produces through the
server's own scratch path (and is refused a normal Medium one)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from serve.engine import vision

LOW_LABEL = "(ML;OICI;NW;;;LW)"


def _bare(directory):
    """A Vision with just the cache state provenance touches, so the digest logic is tested without an encoder."""
    v = vision.Vision.__new__(vision.Vision)
    v.dir, v.lock, v.cache, v.cache_bytes, v.pinned, v.videos = directory, threading.Lock(), {}, 0, {}, {}
    return v


def _set_label(path, level):
    """Set `path`'s mandatory label (L/M/H); True only when it is SHOWN applied. icacls reports success even when a
    label below the caller's own is refused for want of SeTcbPrivilege, so the result is read back, not trusted;
    callers skip when it is False rather than asserting on a label that never landed."""
    if subprocess.run(["icacls", str(path), "/setintegritylevel", f"(OI)(CI){level}"], capture_output=True).returncode:
        return False
    token = {"L": "LW", "M": "ME", "H": "HI"}[level]
    return bool(re.search(rf"\(ML;[^)]*;;;{token}\)", _sddl(path)))


def _sddl(path):
    """`path`'s security descriptor as SDDL text, or "" if it cannot be read."""
    import ctypes
    from ctypes import wintypes
    adv = ctypes.windll.advapi32
    adv.GetNamedSecurityInfoW.restype = wintypes.DWORD
    adv.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p)]
    sd = ctypes.c_void_p()
    if adv.GetNamedSecurityInfoW(str(path), 1, 0x14, None, None, None, None, ctypes.byref(sd)) != 0:
        return ""
    adv.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
    adv.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = \
        [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_wchar_p),
         ctypes.POINTER(wintypes.DWORD)]
    text, size = ctypes.c_wchar_p(), wintypes.DWORD()
    if not adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, 1, 0x14, ctypes.byref(text),
                                                                    ctypes.byref(size)):
        return ""
    return text.value or ""


def _low_python():
    """A python that actually runs at Low integrity, or None. A Low image label is only a claim: a candidate is
    returned only once it has been SHOWN denied a write into an explicitly-Medium dir, so a signed image whose label
    the OS ignores is never mistaken for Low, and no test below can pass on a child that is not truly Low.
    BASALT_TEST_LOW_PYTHON points at one explicitly; otherwise this interpreter itself is tried, which works when
    its file is labeled Low (the deployment this scratch dir exists for; a token-inherited Low interpreter needs no
    Low dir at all, since its own temp dir is already Low)."""
    candidates = []
    env = os.environ.get("BASALT_TEST_LOW_PYTHON")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(sys.executable))
    for cand in candidates:
        try:
            if not cand.is_file() or not vision._runs_low(cand):
                continue
            with tempfile.TemporaryDirectory() as d:
                med = Path(d) / "med"
                med.mkdir()

                def denied():
                    r = subprocess.run([str(cand), "-c", "import sys; open(sys.argv[1], 'wb').write(b'x')",
                                        str(med / "p")], capture_output=True)
                    return r.returncode != 0 and not (med / "p").exists()

                if _set_label(med, "M") and denied():
                    return cand
        except OSError:
            continue
    return None


def _low_encoder():
    """(image, write) for a genuinely Low encoder, or None if this machine cannot give one. `image` is the Low image
    to hand `_vision_dir` so it builds the Low scratch dir; `write(target)` runs the Low process to create `target`."""
    py = _low_python()
    if py is None:
        return None

    def write(target):
        subprocess.run([str(py), "-c", "import sys; open(sys.argv[1], 'wb').write(b'sve')", str(target)],
                       capture_output=True)
        return target.is_file()

    return py, write


@unittest.skipUnless(vision.os.name == "nt", "mandatory labels are a Windows thing")
class Label(unittest.TestCase):
    def test_labeled_low(self):
        directory = vision._labeled_dir()
        self.assertIsNotNone(directory)
        try:
            sddl = _sddl(directory)
            self.assertIn(LOW_LABEL, sddl)                    # Low, inherited by everything placed here
            self.assertIn("FA;;;OW", sddl)                    # and still private to the owner
            (directory / "probe.bin").write_bytes(b"x")       # the server writes down into it
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def test_vision_dir_falls_back_when_the_helper_refuses(self):
        """When the encoder IS Low but the Low dir cannot be made, `_vision_dir` still returns a usable dir. Both
        helpers are forced so this exercises the fallback branch itself, not the None-handling of an absent exe."""
        low, labeled = vision._runs_low, vision._labeled_dir
        vision._runs_low = lambda exe: True                   # the gate takes the Low branch
        vision._labeled_dir = lambda: None                    # but the OS refuses to make it
        directory = None
        try:
            directory = vision._vision_dir("encoder.exe")
            self.assertTrue(directory.is_dir())               # tempfile's own private dir, not a Low one
            self.assertNotIn(LOW_LABEL, _sddl(directory))
        finally:
            vision._runs_low, vision._labeled_dir = low, labeled
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)


@unittest.skipUnless(vision.os.name == "nt", "mandatory labels are a Windows thing")
class Gating(unittest.TestCase):
    """The dir is labeled Low only when the encoder image is Low; an ordinary encoder keeps tempfile's private dir."""

    def _labeled_copy(self, tmp, level):
        src = Path(sys.executable)
        dst = tmp / f"{src.stem}-{level}.exe"
        shutil.copy2(src, dst)
        if not _set_label(dst, level):
            self.skipTest("icacls could not set an integrity label here")
        return dst

    def test_runs_low_is_false_without_a_low_label(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            medium = tmp / "plain.exe"
            shutil.copy2(sys.executable, medium)
            self.assertFalse(vision._runs_low(medium))        # no mandatory label: not Low
            self.assertFalse(vision._runs_low(None))
            self.assertFalse(vision._runs_low(tmp / "missing.exe"))

    def test_runs_low_is_true_for_a_low_label(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(vision._runs_low(self._labeled_copy(Path(d), "L")))   # skips if the label is refused

    def test_vision_dir_keeps_an_ordinary_encoder_unlabeled(self):
        with tempfile.TemporaryDirectory() as d:
            medium = Path(d) / "plain.exe"
            shutil.copy2(sys.executable, medium)
            normal = vision._vision_dir(medium)
            try:
                self.assertNotIn(LOW_LABEL, _sddl(normal))    # an ordinary encoder: no Low write opened to the box
            finally:
                shutil.rmtree(normal, ignore_errors=True)

    def test_vision_dir_labels_low_for_a_low_image(self):
        with tempfile.TemporaryDirectory() as d:
            low = vision._vision_dir(self._labeled_copy(Path(d), "L"))            # skips if the label is refused
            try:
                self.assertIn(LOW_LABEL, _sddl(low))          # a Low encoder: the dir is labeled down to it
            finally:
                shutil.rmtree(low, ignore_errors=True)


@unittest.skipUnless(vision.os.name == "nt", "mandatory labels are a Windows thing")
class LowEncoder(unittest.TestCase):
    """The reviewer's end-to-end: a genuinely Low encoder creates the .sve through the server's scratch path, and is
    refused a normal Medium one. Skips, never fakes, when the machine cannot give a Low process."""

    def test_low_encoder_writes_the_sve_through_the_server_path(self):
        enc = _low_encoder()
        if enc is None:
            self.skipTest("no genuinely-Low encoder on this machine (set BASALT_TEST_LOW_PYTHON to one)")
        image, write = enc
        scratch = vision._vision_dir(image)                   # the server's own scratch dir, for a Low encoder
        try:
            self.assertIn(LOW_LABEL, _sddl(scratch))
            part, sve = scratch / "k.part", scratch / "k.sve"
            self.assertTrue(write(part))                      # the Low encoder writes the .part, as the engine does
            os.replace(part, sve)                             # the Medium server renames it to .sve, as Vision does
            self.assertTrue(sve.is_file())                    # the Low file survived a Medium rename
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def test_low_encoder_is_denied_a_normal_medium_scratch_dir(self):
        """Fail-before: without the Low label the very same Low write is refused, so the label is what enables it."""
        enc = _low_encoder()
        if enc is None:
            self.skipTest("no genuinely-Low encoder on this machine (set BASALT_TEST_LOW_PYTHON to one)")
        _image, write = enc
        with tempfile.TemporaryDirectory() as d:
            med = Path(d) / "med"
            med.mkdir()
            if not _set_label(med, "M"):
                self.skipTest("icacls could not set an integrity label here")
            self.assertFalse(write(med / "k.sve"))

    def test_a_low_process_tampering_a_cached_sve_is_detected(self):
        """The reviewer's cache-tampering ask, end to end: a same-user Low process really can overwrite a cached .sve
        (the scratch dir is Low-writable), and the provenance digest taken at publish is what keeps the tampered bytes
        from reaching the model. Fail-before is the overwrite succeeding at all; the guard is the hit then being dropped."""
        enc = _low_encoder()
        if enc is None:
            self.skipTest("no genuinely-Low encoder on this machine (set BASALT_TEST_LOW_PYTHON to one)")
        py, _write = enc

        def low_write(path, payload):
            subprocess.run([str(py), "-c", "import sys; open(sys.argv[1], 'wb').write(sys.argv[2].encode())",
                            str(path), payload], capture_output=True)
            return path.is_file()

        scratch = vision._vision_dir(py)                    # the Low scratch dir a Low encoder gets
        try:
            v = _bare(scratch)
            sve = scratch / "k.sve"
            self.assertTrue(low_write(sve, "original"))     # the Low encoder publishes the cached embedding
            v._remember("k", sve, 3)                        # the server takes its digest, as a cache hit would trust it
            self.assertEqual(v._read_verified("k"), b"original")   # intact: these are the bytes the model would get
            self.assertTrue(low_write(sve, "evil"))         # a same-user Low process replaces it (the exposure)
            self.assertEqual(sve.read_bytes(), b"evil")     # the overwrite landed: this is the tampering Ask #3 named
            self.assertIsNone(v._read_verified("k"))        # provenance catches it: the poisoned bytes never reach the model
            self.assertNotIn("k", v.cache)                  # dropped, so the next request re-encodes
            self.assertEqual(v.cache_bytes, 0)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class Provenance(unittest.TestCase):
    """Provenance on the cached embedding, on every platform: the bytes the server would feed the model must match
    what the encoder published, because on the Low-encoder deployment the scratch dir is writable by a same-user Low
    process and the cached .sve survives unload/restart."""

    def test_an_intact_cached_sve_is_returned_as_verified_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            v = _bare(Path(d))
            sve = Path(d) / "k.sve"
            sve.write_bytes(b"original")
            self.assertEqual(v._remember("k", sve, 3), (b"original", 3))   # publish hands back the bytes it digested
            self.assertEqual(v._read_verified("k"), b"original")           # hit: the same bytes, digest matched

    def test_a_tampered_cached_sve_is_dropped_and_not_returned(self):
        with tempfile.TemporaryDirectory() as d:
            v = _bare(Path(d))
            sve = Path(d) / "k.sve"
            sve.write_bytes(b"original")
            v._remember("k", sve, 3)
            sve.write_bytes(b"evil")                        # a same-user process overwrites the cached embedding
            self.assertIsNone(v._read_verified("k"))        # provenance catches it
            self.assertNotIn("k", v.cache)                  # dropped, so the next request re-encodes
            self.assertEqual(v.cache_bytes, 0)

    def test_a_vanished_cached_sve_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            v = _bare(Path(d))
            sve = Path(d) / "k.sve"
            sve.write_bytes(b"original")
            v._remember("k", sve, 3)
            sve.unlink()                                    # gone, not merely changed
            self.assertIsNone(v._read_verified("k"))
            self.assertNotIn("k", v.cache)


if __name__ == "__main__":
    unittest.main()
