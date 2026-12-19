"""Twenty native load and diagnostics checks. Never start a real inference worker."""

import json
from pathlib import Path

from native_smoke import api, base, execute, load, s, simple, text, value


def get(route):
    reply = s.get(api + route, timeout=20)
    reply.raise_for_status()
    return reply.json()


def loader(mode="on demand", **changes):
    node = load(2)["1"]
    node["inputs"].update(load=mode)
    node["inputs"].update(changes)
    return node


def check(n, node=None, verify=False, source="node", readiness="cold"):
    graph = {"2": simple("AMF_Diagnostics", verify=verify), "3": text("2", 0)}
    if node:
        if base.endswith(":8297/"):
            assert node["inputs"]["load"] == "on demand"
        graph["1"] = node
        graph["2"]["inputs"]["runtime"] = ["1", 0]
        graph["4"] = text("1", 1)
    result = execute("configuration", graph)
    data = json.loads(value(result, "3"))
    cfg = data["config"]
    assert data["config_source"] == source and data["readiness"] == readiness
    if node:
        assert cfg == json.loads(value(result, "4"))
    assert data["model"]["root"] == cfg["models"]
    assert data["model"]["precision"] == cfg["disk_precision"]
    assert data["model"]["hashed"] == verify
    assert get("info")["readiness"] == readiness
    print(
        "ROUND",
        n,
        source,
        readiness,
        cfg["runtime"],
        cfg["precision"],
        "hashed" if verify else "quick",
        "ready",
        data["model"]["ready"],
        flush=True,
    )
    return data


def files_only():
    # This test machine has local BF16, INT4 and INT8 weights. No real model is woken.
    defaults = check(1, source="settings")
    assert defaults["model"]["ready"] and defaults["installed"]
    cpu = check(2, loader(device="cpu"))
    assert cpu["model"]["ready"] and cpu["config"]["tier"] == "CPU"
    assert cpu["config"]["runtime"] == "transformers" and cpu["config"]["precision"] == "bf16"
    quant = check(3, loader(runtime="vllm", precision="int4"))
    assert quant["model"]["ready"] and quant["config"]["precision"] == "int4"
    full = check(4, loader(runtime="vllm", precision="int8"), verify=True)
    assert full["model"]["ready"] and not full["model"]["invalid"] and full["config"]["precision"] == "int8"
    missing = check(5, loader(runtime="vllm", precision="fp8"))
    assert not missing["model"]["ready"] and "lm-fp8/config.json" in missing["model"]["missing"]
    draft = check(6, loader(runtime="vllm", precision="fp8", drafter=True))
    assert any(name.endswith("prepared-v1.json") for name in draft["model"]["missing"])
    assert "--prepare-drafter" in draft["model"]["hint"]
    print("Six local model checks passed")


def release(n):
    result = execute("release", {"1": simple("AMF_Release"), "2": text("1", 0)})
    assert value(result, "2") == "released"
    state = get("startup")
    assert state["readiness"] == "cold" and not state["busy"]
    assert not ({"models_root", "loads", "warmup_metrics"} & state.keys())
    print("ROUND", n, "released and cleared", flush=True)


def generate(n, node):
    g = load(1)
    g["1"]["inputs"].update(runtime=["5", 0], duration=1.28, seed=100 + n)
    g["5"] = node
    g["3"] = text("1", 6)
    g["6"] = text("5", 1)
    result = execute("runtime to generation", g)
    metadata = json.loads(value(result, "3"))
    asserted = json.loads(value(result, "6"))
    assert metadata["id"] == value(result, "4") and result["2"]["audio"]
    assert metadata["config"].get("fingerprint") == "fixture"
    assert all(metadata["config"][k] == v for k, v in asserted.items())
    assert metadata["status"] == "complete" and metadata["samples"] == 61440
    print("ROUND", n, "generated", asserted["loop_depth"], metadata["id"], flush=True)


def fixture_only():
    sandbox = Path(".dev/native-sandbox/user/ACE/default/library").resolve()
    if Path(get("settings")["audio"]).resolve() != sandbox:
        raise RuntimeError("Refusing to run outside native-sandbox")
    options = dict(runtime="transformers", device="cpu", precision="bf16", loop_depth=1, compile_audio="off")

    def node(mode, **changes):
        return loader(mode, **{**options, **changes})

    dry = check(7, node("on demand"))
    assert not dry["model"]["ready"] and dry["model"]["missing"]
    now = check(8, node("load now"), readiness="ready")
    assert not now["config"]["full_warmup"] and "warmup_metrics" not in get("startup")
    live = check(9, source="active", readiness="ready")
    assert live["config"]["loop_depth"] == 1
    alternate = check(10, node("on demand", loop_depth=3), readiness="ready")
    assert alternate["config"]["loop_depth"] == 3
    assert get("diagnostics")["config"]["loop_depth"] == 1
    generate(11, node("load now"))
    release(12)
    release(13)
    warm = check(14, node("warm up", loop_depth=2), readiness="ready")
    assert warm["config"]["full_warmup"] and get("startup")["warmup_metrics"]["readiness"] == "ready"
    generate(15, node("warm up", loop_depth=2))
    release(16)
    verified = check(17, node("verify and warm up", loop_depth=3), verify=True, readiness="ready")
    assert verified["config"]["full_warmup"] and get("startup")["warmup_metrics"]["seed"] == 831001
    generate(18, node("on demand", loop_depth=3))
    assert "warmup_metrics" not in get("startup")
    release(19)
    check(20, source="settings")
    print("Fourteen isolated runtime checks passed")


if __name__ == "__main__":
    if base == "http://127.0.0.1:8297/":
        files_only()
    elif base == "http://127.0.0.1:8298/":
        fixture_only()
    else:
        raise RuntimeError("Use isolated CPU hosts 8297 and 8298")
