"""Run the native forward suite on a tiny pack built by the checkpoint converter."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "convert"))
from test_checkpoint_glm5next_nvfp4 import Glm5NextNvfp4CheckpointTest, build_exl3


def main(binary, fmt):
    fixture = Glm5NextNvfp4CheckpointTest
    fixture.setUpClass()
    try:
        fixture.ran.check_returncode()
        with tempfile.TemporaryDirectory() as tmp:
            pack = build_exl3(fixture.base, Path(tmp)) if fmt == "exl3" else fixture.out
            if not pack.is_file():
                raise FileNotFoundError(pack)
            env = dict(os.environ, GLM5NEXT_TINY_PACK=str(pack))
            env.pop("GLM5NEXT_TINY_PACK_PACKED", None)
            return subprocess.run([binary], env=env, check=False).returncode
    finally:
        fixture.tearDownClass()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
