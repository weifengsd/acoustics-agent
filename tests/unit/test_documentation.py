from pathlib import Path
import subprocess

from tools.check_documentation import check, references


def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "docs").mkdir()
    return tmp_path


def test_local_and_external_references(tmp_path):
    root = repo(tmp_path)
    (root / "docs/target.md").write_text("# Target\n")
    (root / "docs/index.md").write_text("[ok](target.md#heading) [web](https://example.com)\n")
    assert check(root)["errors"] == []


def test_ignored_asset_fails_publication(tmp_path):
    root = repo(tmp_path)
    (root / ".gitignore").write_text("*.png\n")
    (root / "docs/chart.png").write_bytes(b"placeholder")
    (root / "docs/index.md").write_text("![plot](chart.png)\n")
    assert check(root)["errors"][0]["reason"] == "target excluded from publication"


def test_redirect_and_missing_target(tmp_path):
    root = repo(tmp_path)
    (root / "docs/index.html").write_text('<meta http-equiv="refresh" content="0;url=absent.html">')
    assert check(root)["errors"][0]["reason"] == "missing target"


def test_historical_missing_asset_is_disclosed(tmp_path):
    root = repo(tmp_path)
    archive = root / "reports/archive/old"
    archive.mkdir(parents=True)
    (archive / "index.html").write_text('<img src="lost.png">')
    result = check(root)
    assert not result["errors"]
    assert len(result["historical_warnings"]) == 1


def test_code_fence_is_not_a_link(tmp_path):
    path = tmp_path / "example.md"
    path.write_text('```python\nprint("[example](placeholder.md)")\n```\n[real](target.md)\n')
    assert list(references(path)) == ["target.md"]


def test_legacy_report_output_directory(tmp_path, monkeypatch):
    from tools import generate_saga_assessment_report as report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "CASES", [])
    monkeypatch.setattr(report, "paired_shallow_water_comparison", lambda: {})
    monkeypatch.setattr(report, "render", lambda results, comparison: "<html></html>")
    report.main()
    output = tmp_path / "reports/legacy_assessment"
    assert (output / "saga_forward_model_assessment.html").is_file()
    assert (output / "saga_forward_model_assessment.json").read_text() == "[]"
    assert (output / "saga_forward_model_paired_comparison.json").read_text() == "{}"
