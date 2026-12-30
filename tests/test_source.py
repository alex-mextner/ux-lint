import subprocess, sys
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


def test_filter_does_not_weaken_gate(tmp_path):
    (tmp_path / "demo.html").write_text("<button></button>")
    assert (
        subprocess.run(
            [
                sys.executable,
                "-m",
                "agenttools_uxlint_source",
                "check",
                "--root",
                str(tmp_path),
                "--severity",
                "error",
                "--fail-on",
                "warn",
                "demo.html",
            ],
            cwd=tmp_path,
        ).returncode
        == 1
    )


def test_invalid_snapshot(tmp_path):
    source = tmp_path / "bad.json"
    source.write_text("{}")
    result = subprocess.run(
        [sys.executable, "-m", "agenttools_uxlint_source", "run", str(source)]
    )
    assert result.returncode == 4


def test_non_contiguous_descendants():
    nodes = [
        SimpleNamespace(i=i, p=p, text="Save" if i == 3 else "")
        for i, p in enumerate([-1, 0, 0, 1])
    ]
    snapshot = Snapshot({}, nodes)
    assert [n.i for n in snapshot.descendants(1)] == [3]
    assert snapshot.subtree_text[1] and not snapshot.subtree_text[2]


@pytest.mark.parametrize(
    "args",
    [
        ["--rule", "a11y.icon-buton-name"],
        ["--new-only"],
        ["--full", "--new-only"],
        ["--staged"],
        ["--all"],
    ],
)
def test_reject_ambiguous_gate_inputs(tmp_path, args):
    (tmp_path / "index.html").write_text("<button></button>")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "agenttools_uxlint_source",
            "check",
            *args,
            "index.html",
        ],
        cwd=tmp_path,
    )
    assert result.returncode == 4


def test_bad_profile(tmp_path):
    (tmp_path / "uxlint.profile.json").write_text(
        '{"rules":{"severity":{"copy.ellipsis":"warning"}}}'
    )
    (tmp_path / "index.html").write_text("<button></button>")
    result = subprocess.run(
        [sys.executable, "-m", "agenttools_uxlint_source", "check", "index.html"],
        cwd=tmp_path,
    )
    assert result.returncode == 4
