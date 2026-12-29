from __future__ import annotations

import json
from pathlib import Path

from scripts.check_runtime import load_json


ROOT = Path(__file__).parents[1]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8-sig")


def test_release_launcher_extracts_only_package_local_runtime():
    launcher = read("scripts/start-release.ps1")

    assert "$runtimeDirectory = Join-Path $packageRoot 'runtime'" in launcher
    assert "Join-Path $runtimeDirectory 'maabangdream-python.zip'" in launcher
    assert "Join-Path $runtimeDirectory 'python'" in launcher
    assert "Expand-Archive" in launcher
    assert "conda-unpack.exe" in launcher
    assert "check_runtime.py" in launcher
    assert "--portable --mfa-root $packageRoot" in launcher
    assert "Invoke-WebRequest" not in launcher
    assert "Start-Process" in launcher


def test_release_launcher_generates_machine_local_paths_at_first_run():
    launcher = read("scripts/start-release.ps1")

    assert "interface.template.json" in launcher
    assert "$interface.agent.child_exec = $python.Replace" in launcher
    assert "$interface.agent.child_args[0] = $agent.Replace" in launcher
    assert "$interface.agent.child_args =" not in launcher
    assert "profile-manager.json" in launcher
    assert "MAABANGDREAM_MFA_SESSION_ID" in launcher
    assert "$env:MAABANGDREAM_MFA_ROOT = $packageRoot" in launcher
    assert "OrderedStartupTrial" in launcher
    assert "MAABANGDREAM_ORDERED_STARTUP" in launcher


def test_build_and_deploy_require_mfa_with_instance_startup_defaults():
    for script in ("build-windows-release.ps1", "patch-mfa-stop-status.ps1"):
        source = read(f"scripts/{script}")
        assert r"MFAAvalonia\Configuration\InstanceConfiguration.cs" in source
        assert "ApplyStartupDefaults(" in source


def test_cache_cleanup_artifact_paths_match_custom_mfa_whitelist():
    """定制 MFA 只按末级目录名匹配白名单，sidecar 路径必须落在允许的布局内。"""
    release_launcher = read("scripts/start-release.ps1")
    developer_launcher = read("scripts/launch-mfa.ps1")

    # maafw_debug 必须指向名为 debug 的目录；debug\maafw 会被 ValidateTarget 拒绝，
    # 并让整次“清理缓存”在规划阶段失败。
    assert "$maafwDebug = Join-Path $packageRoot 'debug'" in release_launcher
    assert "'debug\\maafw'" not in release_launcher
    # 开发部署下 Agent 的调试产物写在源码仓库的 debug 根，而不是 MFA 目录。
    assert "$maafwDebugDirectory = Join-Path $projectRoot 'debug'" in developer_launcher
    for script in (release_launcher, developer_launcher):
        assert "maafw_debug = $maafw" in script


def test_launchers_write_json_without_bom_and_check_tolerates_bom():
    launcher = read("scripts/start-release.ps1")
    developer_launcher = read("scripts/launch-mfa.ps1")
    checker = read("scripts/check_runtime.py")

    for script in (launcher, developer_launcher):
        assert "[System.Text.UTF8Encoding]::new($false)" in script
    assert "Set-Content -LiteralPath $interfacePath -Encoding utf8" not in launcher
    assert "Set-Content -LiteralPath $deployedInterface -Encoding utf8" not in developer_launcher
    assert "utf-8-sig" in checker
    assert "Unblock-File -LiteralPath $mfa" in launcher


def test_developer_launcher_enables_native_timing_compensation_by_default():
    launcher = read("scripts/launch-mfa.ps1")

    assert "[switch]$NativeTimingTrial" in launcher
    assert "[switch]$DisableNativeTimingCompensation" in launcher
    assert "$agentArgs += '--native-timing-trial'" in launcher
    assert "$agentArgs += '--disable-native-timing-compensation'" in launcher
    assert "$interface.agent.child_args = $agentArgs" in launcher
    assert "Wait-Process -Id $targetProcessId" in launcher
    assert "Native timing compensation flag was not written" in launcher


def test_developer_launcher_uses_utf8_bom_for_windows_powershell():
    launcher = (ROOT / "scripts/launch-mfa.ps1").read_bytes()

    assert launcher.startswith(b"\xef\xbb\xbf")


def test_release_builder_uses_utf8_bom_for_windows_powershell():
    builder = (ROOT / "scripts/build-windows-release.ps1").read_bytes()

    assert builder.startswith(b"\xef\xbb\xbf")


def test_runtime_check_loads_bom_prefixed_interface(tmp_path):
    path = tmp_path / "interface.json"
    path.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps({"interface_version": 2}).encode("utf-8")
    )

    assert load_json(path)["interface_version"] == 2


def test_release_builder_uses_clean_sources_and_excludes_private_state():
    builder = read("scripts/build-windows-release.ps1")
    validator = read("scripts/check_release_package.py")

    assert "ls-files -- agent resource" in builder
    assert "--self-contained true" in builder
    assert "MFAUpdater\\MFAUpdater.csproj" in builder
    assert "-p:PublishSingleFile=true" in builder
    assert "-p:PublishTrimmed=true" in builder
    assert "MFAUpdater.exe" in validator
    assert "conda-pack.exe" in builder
    assert "status --porcelain" in builder
    assert "[switch]$AllowDirty" in builder
    assert "PerformanceProfileSettingsUserControl" in builder
    assert "-p:MaaBanGDreamPackageBuild=true" in builder
    assert '"MaaBanGDream.exe"' in validator
    assert '"MaaBanGDream.deps.json"' in validator
    assert "SupportsSelectedResourceUpdateSource" in builder
    assert "build_native_realtime.ps1" in builder
    assert "create_release_zip.py" in builder
    assert "--flat-root" in builder
    assert '"docs\\release-notes-v$Version.md"' in builder
    assert "resource\\Release.md" in builder
    assert '"resource/Release.md"' in validator
    for notice in (
        "LICENSING-MaaBanGDream.md",
        "TRADEMARKS-MaaBanGDream.md",
        "THIRD-PARTY-NOTICES.md",
        "LICENSE-MaaFramework-LGPL-3.0.md",
    ):
        assert notice in builder
        assert notice in validator
    assert "PolyForm Noncommercial License 1.0.0" in validator
    assert "Required Notice:" in validator
    assert "GNU Lesser General Public License" in validator
    assert "tar.exe -a -c" not in builder
    assert r"agent\realtime\native\maabangdream_realtime.pyd" in builder
    assert "maabangdream_realtime.pyd" in validator
    assert "native realtime extension" in validator
    assert r"packaging\profiles" in builder
    for private_name in (
        "config",
        "logs",
        "profiles",
        "debug",
        "screencap",
        ".maabangdream-backup",
        ".maabangdream-mfa-stop-status.json",
        "profile-manager.json",
        "appsettings.json",
    ):
        assert private_name in builder
        if private_name != "profiles":
            assert private_name in validator


def test_seed_profiles_are_pinned_and_free_of_machine_paths():
    profiles_dir = ROOT / "packaging" / "profiles"
    assert profiles_dir.is_dir()
    selection = json.loads(
        (profiles_dir / "selection.json").read_text(encoding="utf-8")
    )
    assert selection["pinned"]["Expert"] == "expert-20260905233716.json"
    for path in profiles_dir.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        for marker in (r"E:\game", r"D:\Documents", r"C:\Users"):
            assert marker not in text


def test_release_readme_documents_sources_and_first_run():
    release_readme = read("docs/release-package.md")
    project_readme = read("README.md")

    assert "启动 MaaBanGDream.cmd" in release_readme
    assert "coatcn1/MFAAvalonia" in release_readme
    assert "BUILD-INFO.json" in release_readme
    assert "Releases" in project_readme
    assert "fix/speed-only-settings" in project_readme
    assert "resource/Release.md" in release_readme


def test_branded_host_launch_and_upgrade_cleanup():
    launcher = read("scripts/start-release.ps1")
    patcher = read("scripts/patch-mfa-stop-status.ps1")
    developer_launcher = read("scripts/launch-mfa.ps1")
    assert "$mfa = Join-Path $packageRoot 'MaaBanGDream.exe'" in launcher
    assert "-p:MaaBanGDreamPackageBuild=true" in patcher
    assert "'MaaBanGDream.dll'" in patcher
    assert "'MaaBanGDream.runtimeconfig.json'" in patcher
    assert "'MFAAvalonia.runtimeconfig.json'" in launcher
    assert "OR Name = 'MaaBanGDream.exe'" in developer_launcher
    assert "'ColorTextBlock.Avalonia.dll'" in patcher
    assert "$metadata.markdown_sha256" in patcher
    assert "Copy-Item -LiteralPath $builtMarkdownAssembly -Destination $deployedMarkdownAssembly" in patcher


def test_v136_launcher_uses_native_mfa_update_flow():
    launcher = read("packaging/start-maabangdream.cmd")
    normalizer = read("scripts/normalize-release-directory.ps1")
    builder = read("scripts/build-windows-release.ps1")

    assert "normalize-release-directory.ps1" in launcher
    assert "update.ps1" not in launcher
    assert "Invoke-WebRequest" not in normalizer
    assert "MaaBanGDream-v$currentVersion-win-x64" in normalizer
    assert "normalize-release-directory.ps1" in builder
    assert "scripts\\update.ps1" not in builder


def test_update_restart_avoids_batch_console_and_keeps_portable_preparation():
    restart = read("scripts/restart-release.ps1")
    normalizer = read("scripts/normalize-release-directory.ps1")
    builder = read("scripts/build-windows-release.ps1")
    assert "normalize-release-directory.ps1" in restart and "-Inline" in restart
    assert "scripts\\start-release.ps1" in restart
    assert "updater-launch.log" in restart
    assert "cmd /c" not in restart.lower()
    assert "[switch]$Inline" in normalizer
    assert "-WindowStyle Hidden" in normalizer
    assert "'scripts\\restart-release.ps1'" in builder


def test_independent_announcement_is_packaged_and_configured():
    interface = json.loads(read("interface.json"))
    assert interface["welcome"] == "https://raw.githubusercontent.com/coatcn1/MaaBanGDream/main/docs/announcement.md"
    assert read("docs/announcement.md").startswith("# MaaBanGDream")
    assert "'docs\\announcement.md'" in read("scripts/build-windows-release.ps1")


def test_development_document_assets_match_release_version():
    launcher = read("scripts/launch-mfa.ps1")
    interface = json.loads(read("interface.json"))
    assert "'docs/announcement.md'" in launcher
    assert "docs/release-notes-v{0}.md" in launcher
    assert "$interface.version.TrimStart('v')" in launcher
    assert "'resource/Release.md'" in launcher
    assert read(f"docs/release-notes-v{interface['version'].lstrip('v')}.md")
