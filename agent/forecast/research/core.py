"""按本场前缀依次恢复 TIME、FULL、PAIR、INC、J、VC 和 R203。"""

from . import equations as e


def cascade(env, j):
    raw, active = e.issue(env)
    kept, trace = e.survival(env, raw, active, j | {"1500": raw["1500"]})
    keep = kept[e.SURVIVAL_METHOD]
    bids, reason = e.formula(env, active, keep)
    return {
        "active": active,
        "raw": raw["1500"],
        "retained": keep["1500"],
        "vc": bids[e.VC_METHOD]["1500"],
        "supported_modes": bool(trace.get("shared")),
        "common_geometry": bool(reason),
    }


def compute(row, native, prior):
    q = row["q"]
    bundle = e.load()
    bank = e.Bank(bundle)
    bank.catalog.bind(q)
    early = prior[-1]["row"] if prior else None
    previous = e.foundation(early, bundle) if early else None
    rec = e.foundation(row, bundle, previous)
    store = e.Prior(bundle)
    controls = e.enrich(rec, bundle, store)
    elapsed = e.duration(controls, bundle, store, early["core"]["clock"] if early else None)
    if elapsed["status"] != "pair_ready":
        raise ValueError("研究模型缺少时长匹配所需的历史数据")
    stream, stock, cache, seen, core = e.stock_for(q, bundle)
    key, origin, at = row["key"], q["input_sha256"], q["issue"]
    head = dict(
        id=q["event_id"],
        issue=at,
        start=q["start"],
        end=q["end"],
        h=q["horizon"],
        origin=origin,
        mode=q["type"],
        role="1500",
        current=q["current"],
        base=elapsed["pair"],
        seed=elapsed["TIME"]["1500"],
        refs=q["references"],
        archived=False,
        anchor={k: elapsed["pair"][k] for k in ("1000", "1500")},
    )
    prefix = {}
    for t in ("1000", "1500"):
        rows = e.canonical(row["histories"][t], at)
        prefix[t] = {"provider": row["provider"], "rows": rows, "sha": e.digest(rows)}
    packet = dict(
        key=key,
        seq=0,
        previous=stream.tip,
        head=head,
        closed=e.new_releases(q, bank.catalog, seen, set()),
        prefix=prefix,
    )
    tag = dict(id=q["event_id"], at=at, origin=origin, key=key, seq=0, sha=e.digest(packet))
    env, inc, active = stream.accept(packet, tag)
    patients = e.patients(q, stock, bank.catalog)
    jq = q | {"patients": patients, "predictions": {e.INC_METHOD: inc}}
    offers, _ = e.joint_quote(jq, e.native_now(native, q), cache)
    j = offers[e.JOINT_METHOD]
    keep, _ = e.survival(env, inc, active, j)
    quotes, _ = e.formula(env, active, keep[e.SURVIVAL_METHOD])
    vc = quotes[e.VC_METHOD]
    # 按同来源的实际时间顺序恢复当场递推。跨日携带的是原合议值和基准值。
    done = set()
    for item in prior:
        old = item["row"]
        old_record = {"head": old["q"], "key": old["key"], "request": old}
        prior_packet = e.final_packet(
            old_record, old["core"]["before"]["VC"], old["core"]["tag"], core, bank.catalog, seen, done
        )
        e.step(core, prior_packet)
    final = e.final_packet(rec, vc, tag["sha"], core, bank.catalog, seen, done)
    board = e.step(core, final)[0]
    clock = dict(
        at=at,
        h=q["horizon"],
        origin=origin,
        current=q["current"]["1500"],
        base=elapsed["seed_base"]["1500"],
        joint=elapsed["JOINT"]["1500"],
    )
    before = dict(TIME=elapsed["TIME"], FULL=elapsed["full"], PAIR=elapsed["pair"], INC=inc, J=j, VC=vc)
    return dict(
        key=key,
        R203=board,
        before=before,
        clock=clock,
        envelope=env,
        tag=tag["sha"],
        previous_issues=[item["row"]["q"]["issue"] for item in prior],
    )
