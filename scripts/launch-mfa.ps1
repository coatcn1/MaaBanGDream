param(
    [string]$MfaRoot,
    [string]$CondaRoot,
    [string]$EnvironmentName = 'maabangdream',
    [switch]$OrderedStartupTrial,
    [switch]$NativeTimingTrial,
    [switch]$CooperativeMemberLoadingGuardTrial,
    [switch]$RegionalLevelDriftTrial,
    [switch]$DisableRegionalLevelDrift,
    [switch]$DisableNativeTimingCompensation,
    [switch]$DisableVisualObservation,
    [switch]$VisualObserveOnly,
    [switch]$DisableSevereRecovery,
    [switch]$DisableAdaptiveRandomGreat,
    [switch]$DisableContinuousFast,
    [switch]$DisableFeedbackPriority,
    [switch]$DisableEarlyFeedback,
    [switch]$DisableRecoveryGuard,
    [switch]$VerifyAdbEndpoint
)

$ErrorActionPreference = 'Stop'
function Get-DevelopmentBuildInfo {
    param([string]$RepositoryRoot)

    $buildInfo = [ordered]@{
        commit = ''
        dirty = $null
        synced_at = [DateTimeOffset]::Now.ToString('o')
    }
    # Git 缺失、无提交或查询失败只降级显示，不阻断已有开发启动流程。
    try {
        $revision = @(& git -C $RepositoryRoot rev-parse --short=7 HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and $revision.Count -eq 1 -and $revision[0] -match '^[0-9a-fA-F]{7,40}$') {
            $buildInfo.commit = [string]$revision[0]
            $changes = @(& git -C $RepositoryRoot status --porcelain --untracked-files=normal 2>$null)
            if ($LASTEXITCODE -eq 0) {
                $buildInfo.dirty = $changes.Count -gt 0
            }
        }
    }
    catch {
        # 元数据不是演出或配置完整性凭据，不猜测失败查询的修改状态。
    }
    return $buildInfo
}
# 未验收的有序开演候选仅显式启用；已验收的身份规则默认开启。

$env:MAABANGDREAM_ORDERED_STARTUP = if ($OrderedStartupTrial) { '1' } else { '0' }
# 端口身份核验默认启用；保留显式环境 0 回退，旧启用参数仍可强制开启。
$env:MFA_VERIFY_ADB_ENDPOINT = if ($VerifyAdbEndpoint -or $env:MFA_VERIFY_ADB_ENDPOINT -ne '0') { '1' } else { '0' }
# 已验收的等待成本与首命令启动补偿默认启用，仅保留显式关闭入口用于回归排查。

$env:MAABANGDREAM_NATIVE_TIMING_TRIAL = if ($DisableNativeTimingCompensation) { '0' } else { '1' }
$regionalLevelDriftEnabled = -not $DisableRegionalLevelDrift -and (
    $RegionalLevelDriftTrial -or $env:MAABANGDREAM_REGIONAL_LEVEL_DRIFT_TRIAL -ne '0'
)
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
if (-not $MfaRoot) {
    $MfaRoot = Join-Path $workspaceRoot '.tools\MFAAvalonia-profile-v3'
}
if (-not $CondaRoot) {
    $CondaRoot = Join-Path $workspaceRoot '.tools\Miniconda3'
}

$mfaExe = Join-Path $MfaRoot 'MFAAvalonia.exe'
if (Test-Path -LiteralPath (Join-Path $MfaRoot 'MaaBanGDream.exe')) {
    $mfaExe = Join-Path $MfaRoot 'MaaBanGDream.exe'
}
$sourceInterface = Join-Path $projectRoot 'interface.json'
$sourceResource = Join-Path $projectRoot 'resource'
$deployedInterface = Join-Path $MfaRoot 'interface.json'
$deployedProfileManager = Join-Path $MfaRoot 'profile-manager.json'
$deployedResource = Join-Path $MfaRoot 'resource\resource'
$python = Join-Path $CondaRoot "envs\$EnvironmentName\python.exe"
$agent = Join-Path $projectRoot 'agent\server.py'
$profileManager = Join-Path $projectRoot 'agent\profile_manager.py'
$chartSync = Join-Path $projectRoot 'scripts\sync_bestdori_catalog.py'
$chartRoot = Join-Path $projectRoot 'resource\charts'
$chartManifest = Join-Path $chartRoot 'manifest.json'
$profileDirectory = Join-Path $projectRoot 'profiles'
$recordingDirectory = Join-Path $projectRoot 'debug\recordings'
$captureDirectory = Join-Path $projectRoot 'screencap'
# 开发部署下 Agent 的 PROJECT_ROOT 是源码仓库，native-jlog、jittered-charts
# 和录制都写在 $projectRoot\debug；白名单只认末级目录名 debug，因此指向该根目录。
# MFA 自身的 debug（maafw.log）由清理逻辑固定的 <DataRoot>\debug 目标覆盖。
$maafwDebugDirectory = Join-Path $projectRoot 'debug'
$mfaLogDirectory = Join-Path $MfaRoot 'logs'
$instanceConfigDirectory = Join-Path $MfaRoot 'config\instances'
$mfaStopStatusPatch = Join-Path $PSScriptRoot 'patch-mfa-stop-status.ps1'

foreach ($required in ($mfaExe, $sourceInterface, $sourceResource, $python, $agent, $profileManager, $chartSync, $mfaStopStatusPatch)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required MaaBanGDream runtime path is missing: $required"
    }
}

# 开发 Agent 从源码树加载；缺失资产仅用本机固定 NDK 构建，完整资产无需编译。
& $python (Join-Path $PSScriptRoot 'build_android_clock.py') --ensure
if ($LASTEXITCODE -ne 0) {
    throw 'Android observation clock assets are missing, stale, or failed to build locally.'
}

# 运行目录外的 MFA 可能是用户的正式版。先完整枚举，再只停止本次部署目标，
# 发现其它路径的实例时在写入前失败，避免按进程名误伤正式安装目录。

$resolvedTargetMfaPath = (Resolve-Path -LiteralPath $mfaExe).ProviderPath
$targetMfaProcesses = @()
$otherMfaProcesses = @()
Get-CimInstance Win32_Process -Filter "Name = 'MFAAvalonia.exe' OR Name = 'MaaBanGDream.exe'" | ForEach-Object {
    $runningPath = $_.ExecutablePath
    if ([string]::IsNullOrWhiteSpace($runningPath)) {
        $otherMfaProcesses += [PSCustomObject]@{
            ProcessId = $_.ProcessId
            Path = '<unavailable>'
        }
    }
    else {
        $fullRunningPath = (Resolve-Path -LiteralPath $runningPath).ProviderPath
        if ((Split-Path -Parent $fullRunningPath) -ieq (Split-Path -Parent $resolvedTargetMfaPath)) {
            $targetMfaProcesses += $_
        }
        else {
            $otherMfaProcesses += [PSCustomObject]@{
                ProcessId = $_.ProcessId
                Path = $fullRunningPath
            }
        }
    }
}
if ($otherMfaProcesses.Count -gt 0) {
    $otherDetails = $otherMfaProcesses | ForEach-Object {
        "PID $($_.ProcessId): $($_.Path)"
    }
    throw (
        "Another MFAAvalonia instance is running outside this deployment root. " +
        "Refusing to stop it or deploy. Target: $($resolvedTargetMfaPath). " +
        "Close it manually first: " +
        ($otherDetails -join '; ')
    )
}
$targetMfaProcesses | ForEach-Object {
    $targetProcessId = $_.ProcessId
    try {
        Stop-Process -Id $targetProcessId -ErrorAction Stop
    }
    catch {
        if (Get-Process -Id $targetProcessId -ErrorAction SilentlyContinue) {
            throw $_
        }
    }
    # 等旧进程完全退出后再覆盖 interface，避免其退出保存把新参数写回旧值。
    try {
        Wait-Process -Id $targetProcessId -Timeout 10 -ErrorAction Stop
    }
    catch {
        if (Get-Process -Id $targetProcessId -ErrorAction SilentlyContinue) {
            throw $_
        }
    }
}

$dotnetRuntimes = & dotnet --list-runtimes 2>$null
if (-not ($dotnetRuntimes -match '^Microsoft\.NETCore\.App 10\.')) {
    throw 'MFAAvalonia 2.12.0 requires .NET Runtime 10. Install it with: winget install --id Microsoft.DotNet.Runtime.10 --exact'
}

# MFAAvalonia reads interface.json and resources beside its executable. Keep
# source code in the repository, but always refresh this ignored deployment copy.
New-Item -ItemType Directory -Force -Path $deployedResource | Out-Null
foreach ($runtimeDirectory in ($profileDirectory, $recordingDirectory, $captureDirectory, $maafwDebugDirectory, $mfaLogDirectory)) {
    New-Item -ItemType Directory -Force -Path $runtimeDirectory | Out-Null
}
Copy-Item -Path (Join-Path $sourceResource '*') -Destination $deployedResource -Recurse -Force

# Copy-Item 不会清理已从源码删除的文件；仅移除这次流速化后明确废弃的
# NOTE TYPE 识别模板，避免开发运行目录继续携带已经删除的视觉设置资产。
$deployedPerformanceRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $deployedResource 'image\performance_settings')
)
$deployedPerformancePrefix = $deployedPerformanceRoot.TrimEnd(
    [System.IO.Path]::DirectorySeparatorChar
) + [System.IO.Path]::DirectorySeparatorChar
$obsoletePerformanceAssets = @(
    'type_digits.png',
    'type_labels\type_label_1.png',
    'type_labels\type_label_2.png',
    'type_labels\type_label_3.png',
    'type_labels\type_label_4.png',
    'type_labels\type_label_5.png',
    'type_labels\type_label_6.png',
    'type_labels\type_label_7.png'
)
foreach ($relativeAsset in $obsoletePerformanceAssets) {
    $obsoleteAsset = [System.IO.Path]::GetFullPath(
        (Join-Path $deployedPerformanceRoot $relativeAsset)
    )
    if (-not $obsoleteAsset.StartsWith(
        $deployedPerformancePrefix,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "Refusing to remove asset outside deployment root: $obsoleteAsset"
    }
    if (Test-Path -LiteralPath $obsoleteAsset -PathType Leaf) {
        Remove-Item -LiteralPath $obsoleteAsset -Force
    }
}

foreach ($aboutAsset in @('docs/about.md', 'docs/contact.md', 'docs/announcement.md', 'docs/assets/maabangdream-logo-v1.png')) {
    $aboutDestination = Join-Path $MfaRoot $aboutAsset
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $aboutDestination) | Out-Null
    Copy-Item -LiteralPath (Join-Path $projectRoot $aboutAsset) -Destination $aboutDestination -Force
}

# The local chart catalog intentionally stores only Hard/Expert/Special.  A
# normal Copy-Item deployment does not remove Easy/Normal files left by older
# snapshots, so delete only those two known obsolete filenames from validated
# numeric Bestdori song directories.
$deployedBestdoriRoot = [System.IO.Path]::GetFullPath(
    (Join-Path $deployedResource 'charts\bestdori')
)
if (Test-Path -LiteralPath $deployedBestdoriRoot -PathType Container) {
    $deployedBestdoriPrefix = $deployedBestdoriRoot.TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar
    ) + [System.IO.Path]::DirectorySeparatorChar
    foreach ($songDirectory in Get-ChildItem -LiteralPath $deployedBestdoriRoot -Directory) {
        if ($songDirectory.Name -notmatch '^\d+$') {
            continue
        }
        foreach ($obsoleteName in @('easy.json', 'normal.json')) {
            $obsoletePath = [System.IO.Path]::GetFullPath(
                (Join-Path $songDirectory.FullName $obsoleteName)
            )
            if (-not $obsoletePath.StartsWith(
                $deployedBestdoriPrefix,
                [System.StringComparison]::OrdinalIgnoreCase
            )) {
                throw "Refusing to remove chart outside deployment root: $obsoletePath"
            }
            if (Test-Path -LiteralPath $obsoletePath -PathType Leaf) {
                Remove-Item -LiteralPath $obsoletePath -Force
            }
        }
    }
}

$interface = Get-Content -LiteralPath $sourceInterface -Raw -Encoding utf8 | ConvertFrom-Json
# 开发候选使用与同版本发布包一致的说明，便于直接验收阅读弹窗。
$releaseNotes = Join-Path $projectRoot ("docs/release-notes-v{0}.md" -f $interface.version.TrimStart('v'))
if (Test-Path -LiteralPath $releaseNotes -PathType Leaf) {
    Copy-Item -LiteralPath $releaseNotes -Destination (Join-Path $MfaRoot 'resource/Release.md') -Force
}
$interface.resource[0].path = @('./resource/resource')
$interface.agent.child_exec = $python.Replace('\', '/')
$agentArgs = @($agent.Replace('\', '/'))
if (-not $DisableAdaptiveRandomGreat) { $agentArgs += '--adaptive-random-great' }
if (-not $DisableEarlyFeedback) { $agentArgs += '--early-feedback' }
if (-not $DisableRecoveryGuard) { $agentArgs += '--recovery-guard' }
if (-not $DisableFeedbackPriority) { $agentArgs += '--feedback-priority' }
if (-not $DisableContinuousFast) { $agentArgs += '--continuous-fast-feedback' }
if (-not $DisableVisualObservation) {
    # 仅开发版显式启用联合判定。禁用优先，回退不改 Profile 或普通三票逻辑。
    if ($VisualObserveOnly) {
        $agentArgs += '--visual-observe-only'
    }
    else {
        $agentArgs += '--visual-joint-feedback'
        if (-not $DisableSevereRecovery) {
            $agentArgs += '--visual-severe-recovery'
        }
    }
}
if ($DisableNativeTimingCompensation) {
    $agentArgs += '--disable-native-timing-compensation'
}
else {
    # MFA 启动 Agent 时可能不保留父进程临时环境，命令行参数是可核验的传递通道。

    $agentArgs += '--native-timing-trial'
}
if ($CooperativeMemberLoadingGuardTrial) {
    # 旧参数仅兼容保留；Agent 会记录已忽略，不能覆盖界面保存的开关。
    $agentArgs += '--cooperative-member-loading-guard-trial'
}
if ($regionalLevelDriftEnabled) {
    # 用可核验的命令行传递实际状态，避免 MFA 子进程丢失临时环境变量。
    $agentArgs += '--regional-level-drift-trial'
}
else {
    $agentArgs += '--disable-regional-level-drift'
}
$interface.agent.child_args = $agentArgs
$interfaceJson = $interface | ConvertTo-Json -Depth 100
[System.IO.File]::WriteAllText(
    $deployedInterface,
    $interfaceJson,
    [System.Text.UTF8Encoding]::new($false)
)
$deployedAgentArgs = @(
    (Get-Content -LiteralPath $deployedInterface -Raw -Encoding utf8 |
        ConvertFrom-Json).agent.child_args
)
if ((('--adaptive-random-great' -in $deployedAgentArgs) -ne (-not $DisableAdaptiveRandomGreat)) -or
    (('--recovery-guard' -in $deployedAgentArgs) -ne (-not $DisableRecoveryGuard)) -or
    (('--early-feedback' -in $deployedAgentArgs) -ne (-not $DisableEarlyFeedback)) -or
    (('--feedback-priority' -in $deployedAgentArgs) -ne (-not $DisableFeedbackPriority)) -or
    (('--continuous-fast-feedback' -in $deployedAgentArgs) -ne (-not $DisableContinuousFast))) {
    throw 'Random GREAT or feedback flag mismatch in deployed interface.json'
}
if ((('--visual-observe-only' -in $deployedAgentArgs) -ne (-not $DisableVisualObservation -and $VisualObserveOnly)) -or
    (('--visual-severe-recovery' -in $deployedAgentArgs) -ne (-not $DisableVisualObservation -and -not $VisualObserveOnly -and -not $DisableSevereRecovery)) -or
    (('--visual-joint-feedback' -in $deployedAgentArgs) -ne (-not $DisableVisualObservation -and -not $VisualObserveOnly))) {
    throw 'Visual observation flag mismatch in deployed interface.json'
}
if (
    -not $DisableNativeTimingCompensation -and
    '--native-timing-trial' -notin $deployedAgentArgs
) {
    throw 'Native timing compensation flag was not written to deployed interface.json'
}
if (
    $DisableNativeTimingCompensation -and
    '--disable-native-timing-compensation' -notin $deployedAgentArgs
) {
    throw 'Native timing compensation disable flag was not written to deployed interface.json'
}
if (
    $CooperativeMemberLoadingGuardTrial -and
    '--cooperative-member-loading-guard-trial' -notin $deployedAgentArgs
) {
    throw 'Cooperative member loading guard trial flag was not written to deployed interface.json'
}
if ($regionalLevelDriftEnabled -and '--regional-level-drift-trial' -notin $deployedAgentArgs) {
    throw 'Regional level drift enable flag was not written to deployed interface.json'
}
if (-not $regionalLevelDriftEnabled -and '--disable-regional-level-drift' -notin $deployedAgentArgs) {
    throw 'Regional level drift disable flag was not written to deployed interface.json'
}

# The custom MFA settings page reads this ignored, machine-local sidecar. It is
# deliberately generated here so neither usernames nor repository paths enter Git.
$profileManagerConfig = [ordered]@{
    version = 1
    development_build = Get-DevelopmentBuildInfo -RepositoryRoot $projectRoot
    child_exec = $python
    child_args = @($profileManager)
    chart_sync = [ordered]@{
        child_exec = $python
        child_args = @(
            $chartSync
            '--output-root'
            $chartRoot
            '--jacket-server'
            'cn'
            '--jacket-fallback-server'
            'jp,en'
            '--prune-other-difficulties'
        )
        working_directory = $projectRoot
        manifest_path = $chartManifest
    }
    environment = [ordered]@{
        resolution = @(1280, 720)
        dpi = 240
        game_fps = 60
        render_quality = 'standard'
        note_speed = 2.0
    }
    artifact_paths = [ordered]@{
        profiles = $profileDirectory
        realtime_recordings = $recordingDirectory
        result_captures = $captureDirectory
        maafw_debug = $maafwDebugDirectory
        mfa_logs = $mfaLogDirectory
    }
}
$profileManagerJson = $profileManagerConfig | ConvertTo-Json -Depth 10
[System.IO.File]::WriteAllText(
    $deployedProfileManager,
    $profileManagerJson,
    [System.Text.UTF8Encoding]::new($false)
)

# MFA defaults to continuing the queue when a MaaFramework task fails. That
# converts Tasker.Task.Failed into a misleading "all tasks completed" message.
# Preserve the framework result so MFA uses its native failure log/toast path.
if (Test-Path -LiteralPath $instanceConfigDirectory) {
    Get-ChildItem -LiteralPath $instanceConfigDirectory -Filter '*.json' -File | ForEach-Object {
        $instanceConfig = Get-Content -LiteralPath $_.FullName -Raw -Encoding utf8 | ConvertFrom-Json
        $instanceConfig | Add-Member -NotePropertyName 'ContinueRunningWhenError' -NotePropertyValue $false -Force
        # MaaTouch's injected events are silently ignored by the game's live
        # screen on LDPlayer 9 after emulator restarts, while Minitouch stays
        # reliable.  The ADB device probe resets InputMethods on every MFA
        # start, so pin the input mode here (the UI setting overrides it).
        $instanceConfig | Add-Member -NotePropertyName 'AdbControlInputType' -NotePropertyValue 'MinitouchAndAdbKey' -Force
        $instanceJson = $instanceConfig | ConvertTo-Json -Depth 100
        [System.IO.File]::WriteAllText(
            $_.FullName,
            $instanceJson,
            [System.Text.UTF8Encoding]::new($false)
        )
    }
}

# MFAAvalonia 2.12.0 checks a failed Maa job before its cancellation token.
# With strict failure propagation enabled, that race reports a user stop as a
# failure. Deploy the pinned one-line upstream-compatible status fix once.
& $mfaStopStatusPatch -MfaRoot $MfaRoot
$mfaExe = Join-Path $MfaRoot 'MaaBanGDream.exe'

# Every Agent child launched by this MFA process inherits the same session id.
# The ALAS conflict guard uses it to allow cleanup only after a first warning
# in this exact MFA session; restarting MFA invalidates that authorization.
$env:MAABANGDREAM_MFA_SESSION_ID = [Guid]::NewGuid().ToString('N')
$env:MAABANGDREAM_MFA_ROOT = $MfaRoot
try {
    Start-Process -FilePath $mfaExe -WorkingDirectory $MfaRoot
}
finally {
    Remove-Item Env:MAABANGDREAM_ORDERED_STARTUP -ErrorAction SilentlyContinue
    Remove-Item Env:MFA_VERIFY_ADB_ENDPOINT -ErrorAction SilentlyContinue
    Remove-Item Env:MAABANGDREAM_NATIVE_TIMING_TRIAL -ErrorAction SilentlyContinue
    Remove-Item Env:MAABANGDREAM_MFA_SESSION_ID -ErrorAction SilentlyContinue
    Remove-Item Env:MAABANGDREAM_MFA_ROOT -ErrorAction SilentlyContinue
}

$developmentVersion = if ($profileManagerConfig.development_build.commit) {
    $profileManagerConfig.development_build.commit + $(if ($profileManagerConfig.development_build.dirty -eq $true) { ' · 有本地修改' } elseif ($null -eq $profileManagerConfig.development_build.dirty) { ' · 修改状态未知' })
} else { '' }
Write-Host "MFAAvalonia started with MaaBanGDream 开发版 $developmentVersion"
Write-Host "同步时间：$($profileManagerConfig.development_build.synced_at)"
Write-Host "Project: $projectRoot"
Write-Host "Deployment: $MfaRoot"
Write-Host "Visual observation only: $('--visual-observe-only' -in $deployedAgentArgs)"
Write-Host "Visual joint feedback: $('--visual-joint-feedback' -in $deployedAgentArgs)"
Write-Host "Visual severe recovery: $('--visual-severe-recovery' -in $deployedAgentArgs)"
Write-Host "Adaptive random GREAT: $('--adaptive-random-great' -in $deployedAgentArgs)"
Write-Host "Recovery guard: $('--recovery-guard' -in $deployedAgentArgs)"
Write-Host "Early feedback: $('--early-feedback' -in $deployedAgentArgs)"
Write-Host "Feedback priority: $('--feedback-priority' -in $deployedAgentArgs)"
Write-Host "Continuous FAST feedback: $('--continuous-fast-feedback' -in $deployedAgentArgs)"
Write-Host "Conda environment: $EnvironmentName ($python)"
Write-Host "Ordered startup trial: $([bool]$OrderedStartupTrial)"
Write-Host "Regional level drift identity enabled: $([bool]$regionalLevelDriftEnabled)"
Write-Host "Native timing compensation: $(-not [bool]$DisableNativeTimingCompensation)"
Write-Host "Cooperative member loading guard uses saved runtime option (default enabled); deprecated trial switch ignored: $([bool]$CooperativeMemberLoadingGuardTrial)"
