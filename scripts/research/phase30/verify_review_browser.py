"""Exercise the exact retained Phase 3.0 HTML using a preinstalled cloud browser.

No model invocation, browser download, page rewrite or simulated DOM is used.
The local HTTP server serves the retained HTML bytes unchanged. Results describe
this browser/runtime and these viewports, not geometry quality or printability.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import threading
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SOURCE = "baa8c21df262c3b31af6d0ceb8198f51df6bbb7e"
TREE = "8a100e928be7ad09bb40b5ebf068eeca09e4081c"
RUN_ID = "48009025244"
OBJECT_ID = "co3d-toyplane-581_86168_170640"
EXPECTED_SHA256 = {
    "phase30-study/review.html":
        "3a2603127288b841c6cac65553397d3762983bc662e092275d138d657eda0fca",
    "phase30-study/study_summary.json":
        "118896c543626464c67d694626f304faf164c6f223f215bc6dca7d3bcef59048",
    "phase30-study/task/report.json":
        "ad7d382c4b723897a6c929901a5f22671e304cd62bd99b00cd589ff8ba5a8399",
    "phase30-study/task/raw_mesh.npz":
        "1a4b66ce8c97302b7058ca7e588a8b62a75e35d6fb5c4f612ffd84a1f8a94dff",
    "phase30-study/task/mesh.npz":
        "c3c404998065b274ed53cf907315c1fdbb0510317e9676d688a6e7118c85e7cc",
    "phase30-inputs/job.json":
        "1180d1a8cbc9477ff49c2c4287fe7f63cb025e1d8b6d42d243aa01194558758c",
    "phase30-study/protocol.json":
        "17f3dccc396ed68090ded719afee6fae4f41baf58d64ae495b1a0181cd181c53",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_record(path):
    data = path.read_bytes()
    return {"file": path.name, "size_bytes": len(data), "sha256": digest(data)}


def write_result(output, result):
    temporary = output / "browser_validation.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "browser_validation.json")


class PayloadParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.payloads = []
        self.capturing = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("id") == "review-data":
            require(attrs.get("type") == "application/json", "review-data is not JSON")
            self.payloads.append("")
            self.capturing = True

    def handle_data(self, data):
        if self.capturing:
            self.payloads[-1] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.capturing = False


def bind_artifact(root, result):
    import numpy as np

    root = root.resolve(strict=True)
    identities = {}
    for relative, expected in EXPECTED_SHA256.items():
        path = root / relative
        require(not path.is_symlink() and path.is_file()
                and path.resolve().is_relative_to(root), "unsafe evidence path: " + relative)
        identities[relative] = file_record(path)
        require(identities[relative]["sha256"] == expected,
                "retained evidence SHA mismatch: " + relative)
    study = json.loads((root / "phase30-study/study_summary.json").read_text())
    report = json.loads((root / "phase30-study/task/report.json").read_text())
    job = json.loads((root / "phase30-inputs/job.json").read_text())
    source = study["source"]
    require(study["status"] == "completed" and source["git_head"] == SOURCE
            and source["git_head_tree"] == TREE and source["git_status_porcelain"] == ""
            and source["github"]["GITHUB_RUN_ID"] == RUN_ID
            and source["github"]["GITHUB_RUN_ATTEMPT"] == "1", "source/run mismatch")
    require(report["status"] == "completed" and report["object_id"] == OBJECT_ID
            and job["object_id"] == OBJECT_ID, "completed task identity mismatch")
    require(report["job"]["manifest_sha256"] == EXPECTED_SHA256["phase30-inputs/job.json"],
            "report manifest mismatch")
    html = (root / "phase30-study/review.html").read_bytes()
    parser = PayloadParser()
    parser.feed(html.decode("utf-8"))
    require(len(parser.payloads) == 1, "expected exactly one review-data element")
    payload = json.loads(parser.payloads[0])
    require(payload["object_id"] == OBJECT_ID and len(payload["photos"]) == 8,
            "HTML object/photo identity mismatch")
    require([p["id"] for p in payload["photos"]] == [v["image_id"] for v in job["views"]],
            "HTML photo order mismatch")
    require(payload["metadata"]["input_manifest_sha256"] == report["job"]["manifest_sha256"]
            and payload["metadata"]["engine"] == report["engine"], "HTML/report mismatch")
    meshes = {}
    for key, filename in (("raw", "raw_mesh.npz"), ("derived", "mesh.npz")):
        path = root / "phase30-study/task" / filename
        record = identities["phase30-study/task/" + filename]
        require(report["artifacts"]["mesh"][filename]
                == {k: record[k] for k in ("size_bytes", "sha256")}, "mesh/report mismatch")
        require(payload["meshes"][key]["sha256"] == record["sha256"], "HTML mesh SHA mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            vertices, faces = arrays["vertices"], arrays["faces"]
        require(np.array_equal(vertices, np.asarray(payload["meshes"][key]["vertices"]))
                and np.array_equal(faces, np.asarray(payload["meshes"][key]["faces"])),
                "HTML mesh arrays differ from original NPZ")
        require(len(faces) > 0 and np.isfinite(vertices).all(), "expected a nonempty finite mesh")
        meshes[key] = (vertices, faces)
    result["retained_artifact"] = {
        "source_commit": SOURCE, "source_tree": TREE, "run_id": RUN_ID,
        "run_attempt": 1, "files": identities, "html_npz_arrays_exact_equal": True,
        "original_html_modified": False, "new_model_inference_executed": False,
    }
    return html, payload, meshes


def installed_browser(result):
    attempts = []
    result["browser_discovery"] = {"download_attempted": False, "candidates": attempts}
    seen = set()
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        executable = shutil.which(name)
        if not executable or executable in seen:
            continue
        seen.add(executable)
        record = {"name": name, "path": executable}
        attempts.append(record)
        try:
            probe = subprocess.run([executable, "--version"], capture_output=True,
                                   text=True, timeout=10, check=False)
            record.update(exit_code=probe.returncode, stdout=probe.stdout, stderr=probe.stderr)
            if probe.returncode == 0 and any(x in probe.stdout for x in ("Chrome", "Chromium")):
                record["launcher_file"] = file_record(Path(executable).resolve())
                return executable
        except (OSError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
    raise RuntimeError("No working preinstalled Chrome/Chromium; browser download is forbidden")


def font_environment(result):
    probes = []
    result["font_environment"] = {"source": "official Ubuntu fonts-noto-cjk package",
                                  "probes": probes}
    commands = [
        ["dpkg-query", "-W", "-f=${Package}\t${Version}\n", "fonts-noto-cjk"],
        ["fc-match", ":lang=zh-cn"],
    ]
    for command in commands:
        record = {"command": command}
        probes.append(record)
        try:
            process = subprocess.run(command, capture_output=True, text=True,
                                     timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
            raise RuntimeError("CJK font environment probe failed: " + command[0]) from error
        record.update(exit_code=process.returncode, stdout=process.stdout, stderr=process.stderr)
        require(process.returncode == 0, "CJK font probe failed: " + command[0])
    require(probes[0]["stdout"].startswith("fonts-noto-cjk\t"), "CJK package not recorded")
    require("Noto Sans CJK" in probes[1]["stdout"], "fontconfig did not select Noto Sans CJK")
    result["font_environment"]["status"] = "passed"


def rendered_cjk_title(context, page, record):
    title = page.locator("h1").inner_text().strip()
    chinese_count = sum("\u3400" <= char <= "\u9fff" for char in title)
    record.update(selector="h1", text=title, chinese_codepoint_count=chinese_count,
                  method="Chrome CDP CSS.getPlatformFontsForNode", status="running")
    # This frozen heading contains only Chinese, so its platform glyph usage can
    # be attributed without confusing Latin/whitespace glyphs with CJK coverage.
    require(chinese_count > 0 and chinese_count == len(title), "Unexpected title text")
    session = context.new_cdp_session(page)
    try:
        session.send("DOM.enable")
        session.send("CSS.enable")
        document = session.send("DOM.getDocument", {"depth": 0})
        node = session.send("DOM.querySelector", {
            "nodeId": document["root"]["nodeId"], "selector": "h1"})
        require(node["nodeId"] != 0, "Chrome did not resolve the title node")
        fonts = session.send("CSS.getPlatformFontsForNode", {"nodeId": node["nodeId"]})
        record["platform_fonts"] = fonts["fonts"]
        noto = [font for font in fonts["fonts"] if "Noto Sans CJK" in font["familyName"]]
        noto_glyphs = sum(font["glyphCount"] for font in noto)
        other_glyphs = sum(font["glyphCount"] for font in fonts["fonts"] if font not in noto)
        record.update(noto_sans_cjk_glyph_count=noto_glyphs, other_font_glyph_count=other_glyphs)
        require(noto_glyphs >= chinese_count and other_glyphs == 0
                and all(not font["isCustomFont"] for font in noto),
                "Actual rendered title glyphs are not covered by platform Noto Sans CJK")
        record["status"] = "passed"
    finally:
        session.detach()


@contextmanager
def retained_server(html):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/review.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


STABLE_CANVAS = """async () => {
  const c = document.getElementById('view');
  let last = '', identical = 0;
  const started = performance.now();
  while (performance.now() - started < 30000) {
    await new Promise(resolve => requestAnimationFrame(resolve));
    const png = c.toDataURL('image/png');
    identical = png === last ? identical + 1 : 0;
    if (identical >= 2) return {png, width:c.width, height:c.height};
    last = png;
  }
  throw new Error('Canvas did not stabilize across animation frames');
}"""


def canvas_record(page, output, name):
    import numpy as np
    from PIL import Image

    snapshot = page.evaluate(STABLE_CANVAS)
    raw = base64.b64decode(snapshot["png"].split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        rgba = np.asarray(image.convert("RGBA"))
    visible = int(np.count_nonzero(rgba[..., 3]))
    require(visible > 0, "Canvas is transparent/empty")
    path = output / (name + ".png")
    path.write_bytes(raw)
    return {**file_record(path), "rgba_sha256": digest(rgba.tobytes()),
            "size_wh": [snapshot["width"], snapshot["height"]],
            "nontransparent_pixels": visible, "stable_identical_animation_frames": 3}


def counts(page, expected):
    observed = {}
    for element, amount in (("vertices", len(expected[0])), ("faces", len(expected[1]))):
        text = page.locator("#" + element).inner_text()
        observed[element] = int("".join(c for c in text if c.isdigit()))
        require(observed[element] == amount, "Displayed mesh count mismatch: " + element)
    return observed


def photos(page, expected, key):
    observed = page.evaluate("""async () => Promise.all(
      Array.from(document.querySelectorAll('#photos img')).map(async img => {
        await img.decode();
        return {src:img.currentSrc, complete:img.complete,
                width:img.naturalWidth, height:img.naturalHeight};
      }))""")
    require(len(observed) == 8, "Expected eight rendered photos")
    records = []
    for image, original in zip(observed, expected, strict=True):
        require(image["src"] == original[key] and image["complete"]
                and image["width"] > 0 and image["height"] > 0, "Photo decode/source mismatch")
        records.append({"image_id": original["id"], "source_sha256": digest(image["src"].encode()),
                        "complete": True, "size_wh": [image["width"], image["height"]]})
    return records


def verify_obj(path, expected):
    import numpy as np

    vertices, faces = [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            values = line.split()
            if not values or values[0].startswith("#"):
                continue
            require(len(values) == 4, "Unexpected OBJ record length")
            if values[0] == "v":
                vertices.append([float(x) for x in values[1:]])
            elif values[0] == "f":
                faces.append([int(x) - 1 for x in values[1:]])
            else:
                raise ValueError("Unexpected OBJ record type")
    require(np.array_equal(np.asarray(vertices, dtype=np.float64), expected[0]),
            "Downloaded OBJ vertex values differ from NPZ")
    require(np.array_equal(np.asarray(faces, dtype=np.int64), expected[1]),
            "Downloaded OBJ face indices differ from NPZ")
    return {**file_record(path), "vertex_count": len(vertices), "face_count": len(faces),
            "vertex_values_exact_equal": True, "face_indices_exact_equal": True,
            "numeric_tolerance": 0, "one_based_obj_indices_converted_to_zero_based": True,
            "printability_verified": False}


def exercise_page(browser, base_url, payload, meshes, output, result, name, viewport):
    context = browser.new_context(viewport=viewport, device_scale_factor=1,
                                  accept_downloads=True, service_workers="block")
    case = {"name": name, "viewport": viewport, "status": "running", "console": [],
            "page_errors": [], "request_failures": [], "requests": [], "responses": [],
            "blocked_external_requests": [], "checks": {}}
    result["viewports"].append(case)
    page = context.new_page()
    page.set_default_timeout(30000)
    page.on("console", lambda event: case["console"].append(
        {"type": event.type, "text": event.text}))
    page.on("pageerror", lambda error: case["page_errors"].append(str(error)))
    page.on("requestfailed", lambda request: case["request_failures"].append(
        {"url": request.url, "failure": request.failure}))
    page.on("request", lambda request: case["requests"].append(
        {"url": request.url, "type": request.resource_type, "method": request.method}))
    page.on("response", lambda response: case["responses"].append(
        {"url": response.url, "status": response.status}))

    def route_request(route):
        url = route.request.url
        if url in (base_url + "/review.html", base_url + "/favicon.ico"):
            route.continue_()
        elif urlsplit(url).scheme in ("data", "blob"):
            route.continue_()
        else:
            case["blocked_external_requests"].append(url)
            route.abort("blockedbyclient")

    context.route("**/*", route_request)
    checks = case["checks"]
    try:
        response = page.goto(base_url + "/review.html", wait_until="load", timeout=60000)
        require(response is not None and response.status == 200, "HTML navigation failed")
        baseline = canvas_record(page, output, name + "-baseline-canvas")
        checks["baseline_canvas"] = baseline
        checks["cjk_title_rendering"] = {}
        rendered_cjk_title(context, page, checks["cjk_title_rendering"])
        checks["derived_counts"] = counts(page, meshes["derived"])
        checks["initial_photos"] = photos(page, payload["photos"], "overlay")
        layout = page.evaluate("""() => ({viewport:innerWidth,
          document:document.documentElement.scrollWidth, body:document.body.scrollWidth})""")
        require(max(layout["document"], layout["body"]) <= layout["viewport"] + 1,
                "Horizontal overflow at " + name)
        checks["no_horizontal_overflow"] = {**layout, "passed": True}

        page.locator("#mesh").select_option("raw")
        checks["raw_canvas"] = canvas_record(page, output, name + "-raw-canvas")
        checks["raw_counts"] = counts(page, meshes["raw"])
        page.locator("#mesh").select_option("derived")
        restored = canvas_record(page, output, name + "-derived-restored-canvas")
        require(restored["rgba_sha256"] == baseline["rgba_sha256"], "Mesh switch did not restore")
        checks["derived_counts_after_switch"] = counts(page, meshes["derived"])

        page.locator("#wire").check()
        wire = canvas_record(page, output, name + "-wire-canvas")
        require(wire["rgba_sha256"] != baseline["rgba_sha256"], "Wireframe did not change canvas")
        checks["wireframe"] = wire
        page.locator("#wire").uncheck()
        plain = canvas_record(page, output, name + "-plain-canvas")
        require(plain["rgba_sha256"] == baseline["rgba_sha256"], "Wireframe toggle did not restore")

        canvas = page.locator("#view")
        canvas.scroll_into_view_if_needed()
        box = canvas.bounding_box()
        require(box is not None, "Canvas has no visible bounding box")
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 45, y + 30, steps=3)
        page.mouse.up()
        drag = canvas_record(page, output, name + "-drag-canvas")
        require(drag["rgba_sha256"] != baseline["rgba_sha256"], "Pointer drag did not rotate")
        checks["drag"] = drag
        page.mouse.wheel(0, -180)
        zoom = canvas_record(page, output, name + "-zoom-canvas")
        require(zoom["rgba_sha256"] != drag["rgba_sha256"], "Wheel did not zoom canvas")
        checks["wheel_zoom"] = zoom
        page.locator("#reset").click()
        reset = canvas_record(page, output, name + "-reset-canvas")
        require(reset["rgba_sha256"] == baseline["rgba_sha256"], "Reset did not restore baseline")
        checks["reset"] = reset

        page.locator("#overlay").uncheck()
        checks["photos_without_overlay"] = photos(page, payload["photos"], "rgb")
        require(all(a["source_sha256"] != b["source_sha256"] for a, b in zip(
            checks["initial_photos"], checks["photos_without_overlay"], strict=True)),
            "Mask toggle did not change all eight actual image sources")
        page.locator("#overlay").check()
        checks["photos_overlay_restored"] = photos(page, payload["photos"], "overlay")
        if name == "desktop":
            checks["research_obj_downloads"] = {}
            for key in ("raw", "derived"):
                page.locator("#mesh").select_option(key)
                canvas_record(page, output, name + "-download-" + key + "-canvas")
                counts(page, meshes[key])
                with page.expect_download(timeout=30000) as download_info:
                    page.locator("#download").click()
                download = download_info.value
                require(download.failure() is None, "Browser OBJ download failed")
                require(download.suggested_filename == f"printforge-{key}.obj",
                        "Unexpected download filename")
                destination = output / download.suggested_filename
                download.save_as(destination)
                checks["research_obj_downloads"][key] = verify_obj(destination, meshes[key])
        else:
            checks["research_obj_downloads"] = {"scope": "verified in desktop context"}
        screenshot = output / (name + ".png")
        page.screenshot(path=str(screenshot), full_page=True, timeout=30000)
        case["screenshot"] = {**file_record(screenshot), "role": "visual review, not numeric proof"}
        require(not case["page_errors"] and not case["request_failures"]
                and not case["blocked_external_requests"]
                and not any(item["type"] == "error" for item in case["console"]),
                "Browser error or forbidden external request")
        case["status"] = "passed"
        write_result(output, result)
    except Exception:
        case["status"] = "failed"
        try:
            page.screenshot(path=str(output / (name + "-failure.png")),
                            full_page=True, timeout=5000)
        except Exception:
            pass
        raise
    finally:
        context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": "printforge-phase30-browser-review-v1", "status": "running",
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "viewports": [],
              "browser_execution_performed": False, "browser_download_performed": False,
              "script": file_record(Path(__file__)),
              "validation_source_sha": os.getenv("GITHUB_SHA"),
              "validation_run_id": os.getenv("GITHUB_RUN_ID"),
              "limitations": ["One exact retained HTML and two fixed viewports",
                              "Browser checks do not establish geometry quality or printability",
                              "Actual CJK glyph assertion covers h1; inspect other text visually",
                              "Research OBJ download is separate from pipeline export acceptance"]}
    write_result(args.output, result)
    try:
        result["runtime"] = {"python": platform.python_version(), "platform": platform.platform(),
                             **{name: importlib.metadata.version(name)
                                for name in ("playwright", "numpy", "Pillow")}}
        html, payload, meshes = bind_artifact(args.artifact_root, result)
        font_environment(result)
        executable = installed_browser(result)
        write_result(args.output, result)
        from playwright.sync_api import sync_playwright

        with retained_server(html) as base_url, sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                                args=["--disable-gpu", "--disable-dev-shm-usage",
                                                      "--disable-background-networking"],
                                                timeout=30000)
            result["browser"] = {"executable": executable, "version": browser.version,
                                 "headless": True, "gpu_disabled": True,
                                 "fresh_contexts": True, "user_session_used": False,
                                 "http_origin": base_url, "served_html_sha256": digest(html)}
            result["browser_execution_performed"] = True
            try:
                for name, viewport in (("desktop", {"width": 1440, "height": 1000}),
                                       ("narrow", {"width": 390, "height": 844})):
                    exercise_page(browser, base_url, payload, meshes,
                                  args.output, result, name, viewport)
            finally:
                browser.close()
        result["status"] = "passed"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()}
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_result(args.output, result)
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "browser_execution_performed": result["browser_execution_performed"]}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
