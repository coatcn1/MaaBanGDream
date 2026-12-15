"""从冻结研究输入导出已结算的历史校准参数，不导出目标报价查表。"""

import gzip
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

DIRECTORY = "r288-transfer-the-exact-tail-speed-effect-only-where-the-ordinary-quote-survived-20261206"
CATALOG = "r203-from-live-supported-overlap-20261205"


def digest(blob):
    return sha256(blob).hexdigest()


def export(root, target):
    sources = {}

    def read(path, expected=None):
        raw = path.read_bytes()
        actual = digest(raw)
        if expected is not None and expected != actual:
            raise ValueError("source checksum mismatch: " + path.name)
        sources[path.relative_to(root).as_posix()] = actual
        return json.loads(raw.decode("utf-8-sig"))

    folder = root / DIRECTORY
    lock = read(folder / "prediction-lock.json")
    rows = read(folder / "issued.json", lock["issued"])
    catalog = read(root / CATALOG / "state-index.json")["records"]
    out = []
    for r in rows:
        if r["sample"] != "strict" or r["role"] != "1500":
            continue
        record = catalog[str(r["id"])]
        path = (root / CATALOG / record["object_file"]).resolve()
        if not path.is_relative_to((root / CATALOG).resolve()):
            raise ValueError("historical object escapes catalog")
        raw = path.read_bytes()
        if digest(raw) != record["file_sha256"]:
            raise ValueError("historical object checksum mismatch")
        sources[path.relative_to(root.resolve()).as_posix()] = digest(raw)
        o = json.loads(gzip.decompress(raw))
        labels = {t: o["tiers"][t]["label"] for t in ("1000", "1500")}
        if any(
            not z
            or z["quality"] not in ("post_end_final", "post_aggregate_observation", "isFinal_verified")
            or not o["end_at"] <= z["time"] <= o["available_at"]
            for z in labels.values()
        ):
            raise ValueError("unverified historical settlement")
        z = r["evidence"]
        x = z["common"]
        eligible = z["reason"] == "retained" and abs(x) > 1e-6 and z["common_support"]
        out.append(
            {k: r[k] for k in ("id", "issue", "start", "nominal", "current", "r261", "origin")}
            | {
                "end": o["end_at"],
                "known": o["available_at"],
                "source": record["file_sha256"],
                "label": {t: v["ep"] for t, v in labels.items()},
                "sampling": {"x": x, "eligible": eligible},
            }
        )
    if len(out) != 45 or len({r["id"] for r in out}) != 15:
        raise ValueError("expected 45 strict historical calibration samples")
    payload = {
        "schema": "r301-historical-calibration-v1",
        "sources": sources,
        "visibility": "only members settled strictly before target start; target event excluded",
        "rows": sorted(out, key=lambda r: (r["start"], r["issue"])),
    }
    packed = gzip.compress(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), mtime=0
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(packed)
    print(json.dumps({"rows": len(out), "bytes": len(packed), "sha256": digest(packed)}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("agent/forecast/research/r301-calibration.json.gz"))
    args = parser.parse_args()
    export(args.research_root.resolve(), args.output)
