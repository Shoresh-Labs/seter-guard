"""The package builds, ships the right files, and exposes the seter-guard entry point."""
import subprocess, sys, tarfile, zipfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def dist(tmp_path_factory):
    pytest.importorskip("build")
    out = tmp_path_factory.mktemp("dist")
    subprocess.run([sys.executable, "-m", "build", "--outdir", str(out), str(ROOT)], check=True, capture_output=True)
    return out


def test_wheel_and_sdist_contents(dist):
    wheel, = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        assert {"server.py", "entities.py", "cli.py"} <= set(names)
        assert not any(n.startswith("tests") or n.endswith((".onnx", ".safetensors")) for n in names)
        assert any(n.endswith(".dist-info/licenses/LICENSE") for n in names)
        ep = next(z.read(n).decode() for n in names if n.endswith("entry_points.txt"))
        meta = next(z.read(n).decode() for n in names if n.endswith(".dist-info/METADATA"))
    assert "seter-guard = cli:main" in ep
    assert "Name: seter-guard" in meta and "Requires-Dist: fastapi" in meta
    sdist, = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as t:
        assert not any("/tests/" in n for n in t.getnames())
