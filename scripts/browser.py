"""End-to-end loopback browser checks using a pre-existing Chromium headless shell."""

import argparse
import base64
import json
import os
import select
import subprocess
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Any

type Record = dict[str, Any]
type Command = Callable[..., Record]


def chromium(browser: Path, document: Path, font: Path | None = None) -> list[str]:
    """Use a disposable Chromium profile and the loopback workbench."""
    if document.is_symlink() or document.suffix != ".html" or not document.is_file():
        raise ValueError("A local HTML input is required")
    if browser.name != "chrome-headless-shell" or not browser.is_file():
        raise ValueError("Provide the existing chrome-headless-shell executable")
    font_file = []
    if font is not None:
        suffix = font.suffix.lower()
        if suffix not in {".ttc", ".ttf", ".otf"} or not font.is_file():
            raise ValueError("Provide an existing local TrueType or OpenType font")
        font_file = [
            "--ro-bind",
            str(font.resolve()),
            "/tmp/.local/share/fonts/workbench" + suffix,
        ]
    return [
        "bwrap",
        "--unshare-all",
        "--share-net",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/etc/fonts",
        "/etc/fonts",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        *font_file,
        "--ro-bind",
        str(browser.resolve().parent),
        "/chrome",
        "--ro-bind",
        str(document.resolve()),
        "/input.html",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/",
        "/usr/bin/sh",
        "-c",
        "exec 3<&0 4>&1; exec /chrome/chrome-headless-shell --disable-background-networking "
        "--disable-gpu --disable-dev-shm-usage --no-first-run --remote-debugging-pipe about:blank",
    ]


def _connection(proc: subprocess.Popen[bytes], errors: list[str]) -> Command:
    seq = 0
    data = b""

    def command(
        method: str, params: Record | None = None, session: str | None = None
    ) -> Record:
        nonlocal seq, data
        seq += 1
        req: Record = {"method": method, "params": params or {}, "id": seq}
        if session:
            req["sessionId"] = session
        if proc.stdin is None or proc.stdout is None:
            raise OSError("Closed browser connection")
        proc.stdin.write(json.dumps(req).encode() + b"\x00")
        proc.stdin.flush()
        stop = monotonic() + 65
        while True:
            while b"\x00" not in data:
                delay = stop - monotonic()
                if delay <= 0 or not select.select([proc.stdout], [], [], delay)[0]:
                    raise TimeoutError(method)
                buf = os.read(proc.stdout.fileno(), 2**18)
                if not buf:
                    raise RuntimeError("Browser exited during " + method)
                data += buf
            packet, _, data = data.partition(b"\x00")
            message = json.loads(packet)
            if message.get("method") == "Runtime.exceptionThrown":
                errors.append(str(message["params"])[:500])
            if message.get("id") != seq:
                continue
            if "error" in message:
                raise RuntimeError(message["error"])
            return dict(message["result"])

    return command


def exercise(
    browser: Path,
    port: int,
    folder: Path,
    script: Path,
    observe: bool = False,
    comparisons: bool = False,
    fem: bool = False,
    basics: bool = False,
    operators: bool = False,
    workspaces: bool = False,
    font: Path | None = None,
    language: bool = False,
    english: bool = False,
) -> None:
    document = (
        Path(__file__).resolve().parents[1]
        / "src/scientific_solvers/workbench/static/index.html"
    )
    folder.mkdir(exist_ok=True, parents=True)
    errors: list[str] = []
    with subprocess.Popen(
        chromium(browser, document, font),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            call = _connection(proc, errors)
            print(call("Browser.getVersion")["product"])
            target = call("Target.createTarget", {"url": "about:blank"})["targetId"]
            sid = call("Target.attachToTarget", {"targetId": target, "flatten": True})[
                "sessionId"
            ]

            def send(name: str, params: Record | None = None) -> Record:
                return call(name, params or {}, sid)

            def evaluate(source: str) -> Any:
                response = send(
                    "Runtime.evaluate",
                    {"expression": source, "returnByValue": True, "awaitPromise": True},
                )
                if "exceptionDetails" in response:
                    raise RuntimeError(str(response["exceptionDetails"])[:1100])
                return response["result"].get("value")

            def resize(w: int, h: int) -> None:
                send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False},
                )

            def shot(name: str) -> None:
                evaluate(
                    "new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true))))"
                )
                data = send(
                    "Page.captureScreenshot",
                    {"format": "png", "captureBeyondViewport": False},
                )
                (folder / (name + ".png")).write_bytes(base64.b64decode(data["data"]))

            send("Page.enable")
            send("Runtime.enable")
            resize(1440, 900)
            home = f"http://127.0.0.1:{port}/"

            def load_schemes(query: str, display: str) -> None:
                send("Page.navigate", {"url": home + query})
                ready = """query => new Promise((res,rej)=>{
                  const t=performance.now(); function tick(){
                    if(location.search===query && document.querySelector(".view.ready"))res(true);
                    else if(performance.now()-t>12000)rej(Error(document.body.innerText));
                    else requestAnimationFrame(tick);
                  }tick();
                })"""
                evaluate(f"({ready})({json.dumps(query)})")
                if evaluate("document.documentElement.dataset.display") != display:
                    raise RuntimeError(f"Expected {display} on page {query or 'home'}")

            def choose_english(query: str) -> None:
                load_schemes(query, "zh")
                evaluate('document.querySelector("[data-language=en]").click()')
                if evaluate("document.documentElement.dataset.display") != "en":
                    raise RuntimeError("Language switch failed")

            if language or english:
                choose_english("?preferences")
            if language:
                # An earlier paired preference selects Chinese. Both new choices persist.
                key = "scientific-solvers.display"
                evaluate(f'localStorage.setItem("{key}", "dual")')
                load_schemes("?previous", "zh")
                evaluate('document.querySelector("[data-language=en]").click()')
                evaluate('document.querySelector("[data-language=zh]").click()')
                if evaluate(f'localStorage.getItem("{key}")') != "zh":
                    raise RuntimeError("The Chinese preference did not persist")
                choose_english("?chinese")
                # A browser without access to storage must still allow switching.
                sandbox = send(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {
                        "source": """Object.defineProperty(window,'localStorage',{
                        get(){throw new DOMException('Storage unavailable','SecurityError')}
                    })"""
                    },
                )
                choose_english("?restricted")
                send(
                    "Page.removeScriptToEvaluateOnNewDocument",
                    {"identifier": sandbox["identifier"]},
                )
            if workspaces:
                # Navigate to new documents to test initial entry without prior drafts.
                for scope, selector in {
                    "operators": "#opStage #opAddKind",
                    "orchestrators": "[data-strategy=input_gate]",
                    "benchmarks": "#casePreset",
                    "schemes": "#basicsTab",
                }.items():
                    url = f"{home}?entry={scope}#{scope}"
                    send("Page.navigate", {"url": url})
                    ready = """([name, selector]) => new Promise((res,rej)=>{
                            const t=performance.now(); function tick(){
                            if(location.hash==="#"+name &&
                               document.querySelector("#"+name+"[aria-current=page]") &&
                               document.querySelector(selector)?.getClientRects().length &&
                               (name==="operators"?document.querySelector("#savePlan:enabled"):
                               document.querySelector(".view.ready")))res(true);
                            else if(performance.now()-t>12000)rej(Error(document.body.innerText));
                            else requestAnimationFrame(tick)
                            }tick()
                        })"""
                    evaluate(f"({ready})({json.dumps([scope, selector])})")
                    expected = "en" if english else "zh"
                    if evaluate("document.documentElement.dataset.display") != expected:
                        raise RuntimeError(
                            f"Unexpected language on direct entry to {scope}"
                        )
                    shot("entry-" + scope)
            load_schemes("", "en" if english or language else "zh")
            shot("equation")
            if language:
                evaluate(Path(__file__).with_name("browser-language.js").read_text())
            if workspaces:
                evaluate(Path(__file__).with_name("browser-workspaces.js").read_text())
            if operators:
                evaluate(Path(__file__).with_name("browser-operators.js").read_text())
            if observe:
                evaluate("window.observeTrainingSample = true")
            if comparisons:
                evaluate("window.testComparisonMode = true")
            if fem:
                evaluate("window.testFemMode = true")
            if basics:
                evaluate("window.testBasicsMode = true")
            evaluate(script.read_text())
            figures = 0
            while True:
                result = evaluate("window.test.next()")
                if result["done"]:
                    print("Verified", result.get("value"))
                    break
                step = result["value"]
                if "size" in step:
                    resize(*step["size"])
                if "pinch" in step:
                    x, y = step["pinch"]
                    send(
                        "Emulation.setTouchEmulationEnabled",
                        {"enabled": True, "maxTouchPoints": 2},
                    )
                    for radius in (24, 30, 36, 42, 48):
                        send(
                            "Input.dispatchTouchEvent",
                            {
                                "type": "touchStart" if radius == 24 else "touchMove",
                                "touchPoints": [
                                    {"id": i + 1, "x": x + sign * radius, "y": y}
                                    for i, sign in enumerate((-1, 1))
                                ],
                            },
                        )
                    send(
                        "Input.dispatchTouchEvent",
                        {"type": "touchEnd", "touchPoints": []},
                    )
                    send("Emulation.setTouchEmulationEnabled", {"enabled": False})
                if "box" in step:
                    x, y = step["box"]
                    for kind, dx, dy in (
                        ("mousePressed", -36, -24),
                        ("mouseMoved", 30, 18),
                        ("mouseReleased", 36, 24),
                    ):
                        send(
                            "Input.dispatchMouseEvent",
                            {
                                "type": kind,
                                "x": x + dx,
                                "y": y + dy,
                                "button": "left",
                                "buttons": int(kind != "mouseReleased"),
                                "clickCount": 1,
                                "modifiers": 8,
                            },
                        )
                if "shot" in step:
                    shot(step["shot"])
                if "figure" in step:
                    figures += 1
                    (folder / f"figure-{figures}.png").write_bytes(
                        base64.b64decode(step["figure"], validate=True)
                    )
                if "message" in step:
                    print(step["message"], flush=True)
            if errors:
                raise RuntimeError(str(errors)[:1500])
        finally:
            proc.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument(
        "--font",
        type=Path,
        help="Make an existing CJK font available only inside the disposable browser.",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--english",
        action="store_true",
        help="Run the selected workflow with the stored English preference.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--language",
        action="store_true",
        help="Verify display switching, state preservation and language coverage on a disposable server.",
    )
    mode.add_argument(
        "--workspaces",
        action="store_true",
        help="Exercise all four workspaces on a disposable local server with PyTorch.",
    )
    mode.add_argument(
        "--operators",
        action="store_true",
        help="Exercise training through retention on a disposable server with PyTorch.",
    )
    mode.add_argument(
        "--basics",
        action="store_true",
        help="Exercise degree studies, convergence and analytic plots on a disposable server.",
    )
    mode.add_argument(
        "--fem",
        action="store_true",
        help="Exercise native finite element methods, comparison and zoom on a disposable server.",
    )
    mode.add_argument(
        "--comparisons",
        action="store_true",
        help="Exercise concurrent methods and chart exports. Run against a disposable server with the prepared field operators.",
    )
    mode.add_argument(
        "--observe-training",
        action="store_true",
        help="Exercise sample 0 from a local 1D advection beta=0.1 training file, including its last field.",
    )
    parser.add_argument(
        "--script", type=Path, default=Path(__file__).with_name("browser.js")
    )
    args = parser.parse_args()
    if args.language and args.english:
        parser.error("--language exercises both displays and cannot take --english")
    exercise(
        args.browser,
        args.port,
        args.output,
        args.script,
        args.observe_training,
        args.comparisons,
        args.fem,
        args.basics,
        args.operators,
        args.workspaces,
        args.font,
        args.language,
        args.english,
    )


if __name__ == "__main__":
    main()
