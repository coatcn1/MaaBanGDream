# 第三方组件与权利说明

MaaBanGDream 的非商业许可证只覆盖项目有权许可的自有部分。下列内容继续适用其
各自的许可证或权利人条款。

| 内容 | 位置或发布包内容 | 许可证 / 权利状态 |
| --- | --- | --- |
| MFAAvalonia（含定制版本） | Windows 发布包、`patches/` | GPL-3.0；发布包附带 `LICENSE-MFAAvalonia.txt` |
| MaaFramework 与绑定 | Windows 发布包、Python 运行时 | LGPL-3.0；发布包附带 `LICENSE-MaaFramework-LGPL-3.0.md` |
| EvATive7 minitouch | `agent/realtime/native/vendor/minitouch/` | Apache-2.0，目录内附许可证 |
| nlohmann/json | `native/realtime/third_party/nlohmann/json.hpp` | MIT，版权与许可声明保留在文件内 |
| 歌曲标题 OCR 模型 | `resource/models/song_title_ocr/` | Apache-2.0，详见目录内 `NOTICE.md` |
| BanG Dream! 游戏画面、模板、歌曲封面及相关名称 | `resource/image/`、`resource/charts/` 等 | 权利归各自权利人所有，不由 MaaBanGDream 许可证授予 |
| Bestdori 谱面数据 | `resource/charts/` | 数据来源与使用边界见 `docs/bestdori-chart-repository.md` |
| [Bandori-Pt-Predict-Benchmark v0.3.20](https://github.com/Stakataka-3030/Bandori-Pt-Predict-Benchmark) | `agent/forecast/tsukushi/` 中的终线推理和报点校验，以及 `agent/forecast/research/refs_model.py`、`early_features.py` 中复用的上游特征与投影计算 | Copyright 2026 Stakataka-3030 and contributors，MPL-2.0。随包提供修改后源码、`LICENSE` 与 `LICENSE_SCOPE.md` |
| 活动榜线与派生模型状态 | Bestdori、HHWX 公开数据、`agent/forecast/state.json.gz` 及 `agent/forecast/research/*.json.gz` 中的拟合参数、历史报点和校准样本 | 第三方数据与衍生材料各依原权利条款，未包含上游角色图标或原始采集包 |

精确的 MFAAvalonia 与 MaaFramework 源码提交记录在发布包的 `BUILD-INFO.json`。
