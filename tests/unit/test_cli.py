from pathlib import Path
import re

import pytest

import pyacoustics
from pyacoustics.cli import main


def test_cli_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    assert "acoustics-agent" in capsys.readouterr().out


def test_cli_version_matches_package_and_pyproject(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert pyacoustics.__version__ in capsys.readouterr().out

    pyproject_text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, flags=re.MULTILINE)
    assert match is not None
    assert pyacoustics.__version__ == match.group(1)


def test_cli_run_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])

    assert exc.value.code == 0
    assert "--ray-output" in capsys.readouterr().out
