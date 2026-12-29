# Contributing

All source changes are tracked with Git. Use `feature/<name>` for features and
`fix/<name>` for fixes; do not develop directly on `main`.

Merge pull requests into `main` using squash to comply with the repository's
linear-history rules. Do not create merge commits or rewrite shared history.

## 本地开发

将 MaaBanGDream 和定制 MFAAvalonia 放在同一父目录；界面源码使用 [fix/speed-only-settings](https://github.com/coatcn1/MFAAvalonia/tree/fix/speed-only-settings) 分支。

```text
workplace/
├─ MaaBanGDream/
└─ MFAAvalonia/
```

Python、MaaFramework、MFA 和 .NET 的版本以 [runtime-compatibility.json](runtime-compatibility.json) 为准。从 MaaBanGDream 源码目录运行：

```powershell
.\scripts\setup.ps1
.\scripts\launch-mfa.ps1
```

Agent 和资源改动通过启动脚本同步到开发 MFA；不要用官方 Core DLL 覆盖定制版本，也不要删除配置或 Profile 来修复界面。

开发版通过程序目录里的 `.maabangdream-mfa-stop-status.json` 识别脚本部署，直接运行 EXE 也会停用便携包检查和安装。保留这个部署标记，不要将它复制进便携包。更新开发版请重新运行 `.\scripts\launch-mfa.ps1`。谱面同步可照常使用。

开发版标识记录本次同步时 MaaBanGDream 的 Git 短提交号、本地修改状态和同步时间。有本地修改时，仅凭提交号无法还原全部代码。直接打开 EXE 会沿用上次同步的标识。发布版本号由发布流程维护，不要为追平新标签修改旧开发分支的 `interface.json`。

R301 早报的拟合状态由 `scripts.export_r301_early_state` 从封存的 R297 数据与当前合格历史导出。维护时用固定 Python 从仓库根目录执行 `-X utf8 -B -m scripts.export_r301_early_state <研究目录> <输出文件>`，核对导出的压缩和解压摘要，再更新推理资源及对应校验值。

维护者构建 Windows 完整包：

```powershell
& '..\.tools\Miniconda3\envs\maabangdream\python.exe' `
  -m pip install -r .\requirements-release.txt
.\scripts\build-windows-release.ps1 -Version 1.5.7
```

发布门禁见 [AGENTS.md](AGENTS.md)，运行包约定见 [Windows 运行包](docs/release-package.md)。

## 提交检查

Before committing, run:

```powershell
.\scripts\verify.ps1
git status --short
git diff --check
```

Every user-visible code, dependency, workflow, or behavior change must keep the
concise overview in `README.md` and the dated record in `CHANGELOG.md` in sync
with the verified result. Do not copy detailed investigation logs into the
README; preserve durable engineering constraints in `AGENTS.md` instead.

Review the complete diff and stage only the intended files. Local emulator paths,
credentials, logs, screenshots, profiles, virtual environments, and UI runtimes
must never be committed. Release tags are created only from a clean `main` after
the device acceptance test has passed.

By submitting a contribution, you represent that you have the right to provide
it and agree to license it to MaaBanGDream users under the repository's current
PolyForm Noncommercial License 1.0.0. Any different or additional relicensing
requires separate written consent from the affected copyright holders.
