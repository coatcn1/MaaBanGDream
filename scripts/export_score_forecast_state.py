"""从已核验的上游 JSON 导出点预测运行状态，不携带原始榜线和目标活动。"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def export_state(engine_input, topology, output):
    sample = json.loads(engine_input.read_text(encoding="utf-8"))
    state = sample["state"]
    request = sample["request"]
    completed = set(state["completed_event_ids"])
    if (state["schema"] != "tsukushi-local-state-v1"
            or state["model_ids"] != {"control": "tsukushi-kaori", "members": "tsukushi-aoi"}
            or request["event_id"] in completed
            or len(completed) != len(state["completed_event_ids"])
            or state["training_cutoff_at"] > min(t["issued_at"] for t in request["tasks"])):
        raise ValueError("原始状态版本、成员名单或训练截止不合规")
    fit = state["fit"]
    if hashlib.sha256(encode(fit)).hexdigest() != state["fit_sha256"]:
        raise ValueError("原始引擎状态摘要不符")
    # 只保留归一化历史路径和拟合参数，不需要单独生成成员的展示轨迹。
    compact = {key: fit[key] for key in (
        "tail_pool", "multiplier_samples", "kaori_ratios", "early_progress_paths")}
    calibration = json.loads(topology.read_text(encoding="utf-8"))
    if (calibration["schema"] != "tsukushi-topology-fit-v1"
            or calibration["available_at"] > state["training_cutoff_at"]
            or not calibration["records"]
            or any(row["event_id"] not in completed or row["available_at"] > calibration["available_at"]
                   for row in calibration["records"])
            or any(path["event_id"] not in completed for path in compact["early_progress_paths"])):
        raise ValueError("校准数据与冻结历史不一致")
    compact["topology_t"] = calibration
    result = {key: state[key] for key in ("schema", "model_ids", "completed_event_ids", "training_cutoff_at")}
    result.update(fit=compact, fit_sha256=hashlib.sha256(encode(compact)).hexdigest())
    raw = encode(result)
    output.write_bytes(gzip.compress(raw, mtime=0))
    print("STATE_SHA256", hashlib.sha256(output.read_bytes()).hexdigest())
    print("JSON_SHA256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine_input", "topology", "output"):
        parser.add_argument(name, type=Path)
    export_state(**vars(parser.parse_args()))
