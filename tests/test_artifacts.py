import json
import pytest
import subprocess
import sys

pytest.importorskip("playwright")
pytest.importorskip("cv2")


def test_numbered_screens(tmp_path):
    page = tmp_path / "index.html"
    page.write_text("<button>Save</button>")
    path = tmp_path / "report"
    command = [
        sys.executable,
        "-c",
        "from agenttools_uxlint.local import main; raise SystemExit(main())",
        str(page),
        "--out",
        str(path),
        "--fail-on",
        "never",
    ]
    subprocess.run(command, check=True)
    for width in [390, 1440]:
        assert (path / f"screen-{width}.png").stat().st_size > 0
    data = (path / "findings.json").read_text()
    assert isinstance(json.loads(data), list)
    assert subprocess.run(command).returncode == 2
    assert (path / "findings.json").read_text() == data
