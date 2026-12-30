import subprocess, json, sys
from types import SimpleNamespace
import pytest
from agenttools_uxlint_source.snapshot import Snapshot


def test_source(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<button></button>")
    cmd = [
        sys.executable,
        "-m",
        "agenttools_uxlint_source",
        "check",
        "--root",
        str(tmp_path),
        "--fail-on",
        "warn",
        "page.html",
    ]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1 and "a11y.icon-button-name" in result.stdout
    page.write_text("<button>Save</button>")
    subprocess.run(cmd, cwd=tmp_path, check=True)


def test_cycle():
    with pytest.raises(ValueError):
        Snapshot({}, [SimpleNamespace(i=0, p=1), SimpleNamespace(i=1, p=0)])
