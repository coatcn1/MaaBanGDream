"""从封存的 R297 JSON 阶段和当前已结算历史导出 R301 早报的只读推理参数。"""

import argparse
import gzip
import importlib
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

from agent import score_forecast
from agent.forecast.research import refs

R297 = "r297-reconstruct-additional-early-panels-and-test-the-week-rule-on-cn315-20261206"
ADAPTER = "cn330-ordinary-voice-live-20261127"
STAGES_SHA256 = "224e9fd91e74c300f694f960e96e231f2d41a611358d571ee6bd345a20ca0363"
STAGES_JSON_SHA256 = "d13ae0c7f367cf1ce473083bf7b91a6ba70d6b15ae23be93c6ba00f923155542"


def _digest(data):
    return sha256(data).hexdigest()


def _json(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=lambda x: x.tolist()
    ).encode()


def export(research_root, output):
    research_root, output = research_root.resolve(), output.resolve()
    if output.is_relative_to(research_root) or not sys.dont_write_bytecode or not sys.flags.utf8_mode:
        raise ValueError("请用 -X utf8 -B 运行，输出须在研究目录外")

    def guard(event, args):
        if event.startswith(("socket.", "subprocess.")) or event == "pickle.find_class":
            raise RuntimeError("离线导出禁止网络、子进程和旧二进制状态")
        if event == "open" and isinstance(args[0], (str, bytes)) and isinstance(args[2], int):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.suffix.lower() in (".pkl", ".pickle") or (
                path.is_relative_to(research_root)
                and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
            ):
                raise RuntimeError("研究目录只允许读取受校验的输入")

    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    sys.addaudithook(guard)

    packed = (research_root / R297 / "stages.json.gz").read_bytes()
    if _digest(packed) != STAGES_SHA256:
        raise ValueError("R297 阶段压缩摘要不符")
    raw = gzip.decompress(packed)
    if _digest(raw) != STAGES_JSON_SHA256:
        raise ValueError("R297 阶段内容摘要不符")

    # 研究模块只供导出拟合参数。随包推理从校验后的精简 JSON 读取，不导入研究目录。
    sys.path.insert(0, str(research_root / ADAPTER))
    research = importlib.import_module("replay_live")
    model = research.C
    stages = research.decoder.decode(json.loads(raw), model.np)

    state = score_forecast.load_state()
    frozen = refs.production(state)
    ids = state["completed_event_ids"]
    previous = [frozen["events"][str(i)] for i in ids]
    issue = state["training_cutoff_at"] + 1
    case = dict(event_id=0, issue=issue, previous=previous)
    if (
        model.R.C.CALENDAR["days"] != frozen["calendar"]["days"]
        or model.R.C.CALENDAR["utc_offset_hours"] != frozen["calendar"]["utc_offset_hours"]
    ):
        raise ValueError("研究日历与参考状态不一致")

    def select(rows):
        return model.R.O.allowed_rows(case, rows)[0]

    def fit_pair(rows, constructor, transform=None):
        if transform is not None:
            rows = [dict(r, features=transform(r["features"])) for r in rows]
        shared = constructor(rows)
        aux = model.P.Auxiliary(rows, shared)
        result = {
            k: v
            for k, v in vars(shared).items()
            if k in ("keys", "scale", "center", "coef", "intercept", "trees")
        }
        result["auxiliary"] = {"keys": aux.keys, "coef": aux.beta}
        return result

    def direct(stage):
        return dict(
            endpoint=fit_pair(
                select(stage["endpoints"]),
                lambda r: model.M.ShallowBoost(r, context=True),
                model.I.tree_features,
            ),
            shape=fit_pair(select(stage["shapes"]), model.I.Ridge),
        )

    sparse, dense = stages["intensity_model"], stages["dense_matched"]
    original = select(research.from_json()[1])
    median, mad, agreement = model.Y.W.agreement_history(case, stages["shadow_original"])
    jp = select(stages["jp_increment_model"]["terminal"])
    clock, _ = model.V.C.X.ProfilePool().fit({"issued_at": issue, "event_id": 0}, previous)
    context = model.R.O.D
    asset = dict(
        schema="r301-early-reference-v1",
        trained_at=issue,
        history_ids=ids,
        template_sha256=refs._sha(state["fit"]["early_progress_paths"]),
        profiles=clock.profiles,
        warm_limit=median + mad,
        warm_events=len(agreement["event_ids"]),
        original_training_events=len({r["event_id"] for r in original}),
        sparse=direct(sparse),
        dense=direct(dense),
        heat=fit_pair(select(sparse["heat"]), lambda r: model.I.Ridge(r, deep=False)),
        kink=fit_pair(select(sparse["kink"]), model.I.Ridge),
        jp_models={k: fit_pair(jp, lambda rows: model.J.Ridge(rows, k)) for k in ("plain", "level")},
        jp_history=model.J.context(),
        schools=model.R.M.calendars()[1],
        bands={k: v["bandId"] for k, v in context.CHARACTERS.items() if "bandId" in v},
        vocals=sorted(context.VOCALS),
        pairs={k: sorted(v) for k, v in context.PAIRS.items()},
    )
    raw = _json(asset)
    payload = gzip.compress(raw, mtime=0)
    output.write_bytes(payload)
    print("STATE_SHA256", _digest(payload))
    print("JSON_SHA256", _digest(raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research_root", type=Path)
    parser.add_argument("output", type=Path)
    export(**vars(parser.parse_args()))
