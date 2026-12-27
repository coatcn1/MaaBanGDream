from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).parents[1]
LAUNCHER = ROOT / "scripts" / "launch-mfa.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")
GIT = shutil.which("git")


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    # 合成仓库不继承用户的签名、钩子、忽略项及 Git 路径覆盖。
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(name, None)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _metadata(repository: Path, *, without_git: bool = False) -> dict:
    if not POWERSHELL:
        pytest.skip("PowerShell is required for the actual launch helper")
    env = _environment()
    env["MBD_TEST_LAUNCHER"] = str(LAUNCHER)
    env["MBD_TEST_REPOSITORY"] = str(repository)
    env["GIT_CEILING_DIRECTORIES"] = str(repository.parent)
    if without_git:
        env["PATH"] = ""
    # 只编译并调用函数，绝不执行启动脚本主体、部署或设备连接。
    command = r"""$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$tokens = $null
$parseErrors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($env:MBD_TEST_LAUNCHER, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw ($parseErrors | Out-String) }
$function = $ast.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-DevelopmentBuildInfo' }, $true)
if ($null -eq $function) { throw 'Missing development metadata helper' }
. ([scriptblock]::Create($function.Extent.Text))
Get-DevelopmentBuildInfo -RepositoryRoot $env:MBD_TEST_REPOSITORY | ConvertTo-Json -Compress
"""
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True, text=True, encoding="utf-8-sig", env=env, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout.strip())
    assert set(info) == {"commit", "dirty", "synced_at"}
    assert datetime.fromisoformat(info["synced_at"]).utcoffset() is not None
    return info


def _git(repository: Path, *arguments: str) -> str:
    if not GIT:
        pytest.skip("Git is required for the synthetic checkout")
    result = subprocess.run(
        [GIT, "-c", "commit.gpgsign=false", "-C", str(repository), *arguments],
        capture_output=True, text=True, encoding="utf-8", env=_environment(), timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_development_metadata_falls_back_without_git_or_repository(tmp_path: Path):
    missing_git = _metadata(tmp_path, without_git=True)
    assert missing_git["commit"] == "" and missing_git["dirty"] is None
    non_repository = _metadata(tmp_path)
    assert non_repository["commit"] == "" and non_repository["dirty"] is None
    _git(tmp_path, "init", "-q")
    no_commit = _metadata(tmp_path)
    assert no_commit["commit"] == "" and no_commit["dirty"] is None


def test_development_metadata_tracks_commit_changes_and_ignores_private_files(tmp_path: Path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("ignored-cache/\n", encoding="utf-8")
    (tmp_path / "tracked-source").write_text("baseline", encoding="utf-8")
    _git(tmp_path, "add", ".gitignore", "tracked-source")
    _git(tmp_path, "-c", "user.name=Metadata Test", "-c", "user.email=metadata@example.invalid", "commit", "-qm", "fixture")
    clean = _metadata(tmp_path)
    assert clean["commit"] == _git(tmp_path, "rev-parse", "--short=7", "HEAD")
    assert clean["dirty"] is False
    (tmp_path / "ignored-cache").mkdir()
    (tmp_path / "ignored-cache" / "local-data").write_text("private", encoding="utf-8")
    assert _metadata(tmp_path)["dirty"] is False
    untracked = tmp_path / "new-source"
    untracked.write_text("new", encoding="utf-8")
    assert _metadata(tmp_path)["dirty"] is True
    untracked.unlink()
    (tmp_path / "tracked-source").write_text("edited", encoding="utf-8")
    assert _metadata(tmp_path)["dirty"] is True


def test_development_metadata_is_only_added_to_developer_sidecar():
    launch_bytes = LAUNCHER.read_bytes()
    assert launch_bytes.startswith(b"\xef\xbb\xbf")
    launcher = launch_bytes.decode("utf-8-sig")
    portable = (ROOT / "scripts" / "start-release.ps1").read_text(encoding="utf-8-sig")
    assert "development_build = Get-DevelopmentBuildInfo -RepositoryRoot $projectRoot" in launcher
    assert "$deployedProfileManager = Join-Path $MfaRoot 'profile-manager.json'" in launcher
    assert "$profileManagerJson = $profileManagerConfig | ConvertTo-Json" in launcher
    assert "Write-Host \"MFAAvalonia started with MaaBanGDream 开发版 $developmentVersion\"" in launcher
    assert "MaaBanGDream $($interface.version)" not in launcher
    assert "development_build" not in portable
    assert "$interface.version =" not in launcher
