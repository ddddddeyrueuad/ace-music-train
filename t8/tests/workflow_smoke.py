"""Isolated ComfyUI browser round trip. Create a TestACE user in the test instance first."""

import os, json
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.getenv("AMF_BROWSER"))
    q = b.new_page(viewport={"width": 1440, "height": 940}, locale="zh-CN")
    errors = []
    q.on("pageerror", lambda e: errors.append(str(e)[:200]))
    q.on("pageerror", lambda e: print("ERROR", str(e)[:220]))
    q.on(
        "console", lambda e: print("Console", e.text[:160]) if "amf.js" in e.text or "ACE Music" in e.text else None
    )
    q.goto(os.getenv("AMF_TEST_URL", "http://127.0.0.1:8297/"))
    q.set_default_timeout(30000)
    if not os.getenv("AMF_TEST_SINGLE_USER"):
        q.get_by_text("Select a user").first.click()
        q.get_by_text("TestACE", exact=True).last.click()
        q.get_by_text("Next", exact=True).last.click()
    q.wait_for_function("()=>!!window.app?.graph", timeout=20000)
    q.wait_for_timeout(1500)
    q.keyboard.press("Escape")
    assert len(q.frames) == 1
    Path(".dev").mkdir(exist_ok=True)
    for path in sorted(Path("examples/api").glob("*.json")):
        graph = json.loads((path.parent.parent / path.name).read_text("utf-8"))
        api = json.loads(path.read_text("utf-8"))
        check = q.evaluate(
            """async graph=>{
      await app.loadGraphData(graph,true,true,null,{showMissingNodesDialog:false})
      const {output}=await app.graphToPrompt()
      return {output,buttons:app.graph._nodes.filter(n=>n.type.startsWith('AMF_')).every(n=>!n.amfButton&&!n.widgets?.some(w=>w.type==="button")),nodes:app.graph._nodes.map(n=>[n.title,n.pos[0],n.pos[1],n.size[0],n.size[1]])}
  }""",
            graph,
        )
        output = check["output"]
        assert check["buttons"] and set(output) == set(api), path.name
        for idx, (title, x, y, w, h) in enumerate(check["nodes"]):
            for other, a, bottom, c, d in check["nodes"][:idx]:
                assert x + w <= a or a + c <= x or y + h <= bottom - 30 or bottom + d <= y - 30, (
                    path.name,
                    title,
                    other,
                )
        for i, item in api.items():
            for k, value in item["inputs"].items():
                assert output[i]["inputs"].get(k) == value, (path.name, i, k, value, output[i]["inputs"].get(k))
        print("Imported", path.name, flush=True)
        if path.name[:2] in ("01", "02", "04", "09", "15", "17", "18", "19", "25", "26"):
            q.wait_for_timeout(750)
            q.screenshot(path=f".dev/graph-{path.name[:2]}.png")
            print(check["nodes"], flush=True)
    assert len(q.frames) == 1 and not errors, errors
    print("Native canvas checks passed")
    q.goto("about:blank")
    q.close()
    b.close()
