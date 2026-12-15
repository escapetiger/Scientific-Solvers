"""Exercise one local self-contained research document in an isolated Chromium process."""

import argparse
import base64
import os
import select
import subprocess
from collections.abc import Callable
from pathlib import Path
from time import monotonic

from scientific_solvers import dataset as ds
from study.protocol import private_root, sha

Command = Callable[..., ds.Record]
CHECK_EXPLORER = """(() => {
  const id = name => document.getElementById(name);
  const buttons = name => Array.from(id(name).querySelectorAll('button'));
  const check = (v,reason) => {if (!v) throw new Error(reason)};
  let populations = 0, pairs = 0, projectionChecks = 0;
  const data = JSON.parse(id('observations').textContent);
  for(const family of buttons('family')) {
    family.click();
    for(const profile of buttons('profile')) {
      profile.click();
      const f = family.dataset.value, p = profile.dataset.value;
      const cells = data.cells.filter(c => c.family === f && c.profile === p);
      check(cells.length === 4 && id('results').rows.length === 4, 'missing methods');
      check(id('stress').rows.length === 6 && id('policy').rows.length === 7,'incomplete events');
      check(family.ariaPressed === 'true' && profile.ariaPressed === 'true','selected population');
      const hybrid = cells.find(c => c.method === 'hybrid');
      check(id('cards').querySelector('dd').textContent === hybrid.pass.count+'/'+hybrid.n,'pass count');
      for(const [i,cell] of cells.entries()){
        const row = id('results').rows[i].cells;
        check(row[1].innerText === cell.pass.count+'/'+cell.n,'primary table pass count');
        if(cell.worst !== null) check(Math.abs(parseFloat(row[4].innerText)-100*cell.worst) < .000501,'error');
        if(cell.warm_median_ms.value !== null) check(Math.abs(parseFloat(row[6].innerText.replaceAll(',',''))-cell.warm_median_ms.value) < .00501,'latency');
      }
      for(const opt of id('metric').options){
        id('metric').value = opt.value;
        id('metric').dispatchEvent(new Event('change'));
        check(id('effects').rows.length === 9,'missing paired effect');
        for(const [i,cell] of data.contrasts.filter(c => c.family === f && c.profile === p).entries()){
          const row = id('effects').rows[i].cells;
          check(row[4].innerText === cell.directions[opt.value] && +row[1].innerText === cell[opt.value].n,'wrong effect');
          pairs++;
        }
      }
      for(const q of [1,37,1000,1000000]){
        id('queries').value=q;
        id('queries').dispatchEvent(new Event('input'));
        for(const [i,cell] of cells.entries()){
          const cost = cell.lifecycle;
          const shown = id('cost-bars').querySelectorAll('b')[i].innerText;
          if(cost.costs===null) check(shown==='—','suppressed projection');
          else check(Math.abs(parseFloat(shown.replaceAll(',',''))-cost.first_total_seconds-(q-1)*cost.warm_seconds)<0.00501,'cost value');
          projectionChecks++;
        }
      }
      id('queries').value=0;
      id('queries').dispatchEvent(new Event('input'));
      id('queries').dispatchEvent(new Event('change'));
      check(+id('queries').value===1000000,'retained query count');
      id('volume').value=3;
      id('volume').dispatchEvent(new Event('input'));
      check(+id('queries').value===1000,'range and input disagree');
      check(!/NaN|undefined|Infinity/.test(document.body.innerText),'non-finite display');
      check(document.documentElement.scrollWidth <= innerWidth+1,'page overflow');
      populations++;
    }
  }
  for(const detail of document.querySelectorAll('details')){
    detail.open=true;
    check(document.documentElement.scrollWidth<=innerWidth+1,'details overflow');
    detail.open=false;
  }
  check(populations === (data.scope === 'pilot' ? 6 : 12),'population coverage');
  id('metric').value='error';
  id('metric').dispatchEvent(new Event('change'));
  buttons('family')[0].click();
  buttons('profile')[0].click();
  return {populations,pairs,projectionChecks,width:innerWidth,height:document.documentElement.scrollHeight}
})()"""


def chromium(browser: Path, document: Path) -> list[str]:
    """The browser sees only this HTML input, its runtime, fonts and private tmpfs."""
    if document.is_symlink() or document.suffix != ".html" or not document.is_file():
        raise ValueError("A local HTML input is required")
    if browser.name != "chrome-headless-shell" or not browser.is_file():
        raise ValueError("Provide the existing chrome-headless-shell executable")
    return [
        "bwrap",
        "--unshare-all",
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
        method: str, params: ds.Record | None = None, session: str | None = None
    ) -> ds.Record:
        nonlocal seq, data
        seq += 1
        req: ds.Record = {"method": method, "params": params or {}, "id": seq}
        if session:
            req["sessionId"] = session
        if proc.stdin is None or proc.stdout is None:
            raise OSError("Closed browser connection")
        proc.stdin.write(ds.encode(req) + b"\x00")
        proc.stdin.flush()
        stop = monotonic() + 30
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
            message = ds.obj(ds.decode(packet))
            if message.get("method") == "Runtime.exceptionThrown":
                errors.append(str(message["params"])[:500])
            if message.get("id") != seq:
                continue
            if "error" in message:
                raise RuntimeError(message["error"])
            return ds.obj(message["result"])

    return command


def _inspect(
    call: Command, sid: str, output: Path, report: bool, fields: bool
) -> ds.Record:
    def send(method: str, params: ds.Record | None = None) -> ds.Record:
        return call(method, params, sid)

    def evaluate(expression: str) -> object:
        result = send(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in result:
            raise ValueError(str(result["exceptionDetails"])[:900])
        return ds.obj(result["result"])["value"]

    send("Page.enable")
    send("Runtime.enable")
    loaded = send("Page.navigate", {"url": "file:///input.html"})
    if "errorText" in loaded:
        raise RuntimeError(loaded)
    if (
        evaluate(
            "new Promise(resolve => {const done=() => document.fonts.ready.then(()=>resolve(location.pathname)); if(document.readyState==='complete') done(); else window.addEventListener('load', done, {once:true})})"
        )
        != "/input.html"
    ):
        raise RuntimeError("Unexpected browser location")
    result: ds.Record = {}

    def write(filename: str, encoded: object) -> None:
        content = base64.b64decode(ds.text(encoded), validate=True)
        with (output / filename).open("xb") as file:
            file.write(content)
        result[filename] = {"sha256": ds.digest(content), "bytes": len(content)}

    for width in (960,) if report else (1280, 390):
        send(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
        )
        if report:
            check = ds.obj(
                evaluate("""(() => {
            const pages=[...document.querySelectorAll('.sheet')];
            if (!pages.length || document.images.length<1 || [...document.images].some(x=>!x.complete||!x.naturalHeight)) throw Error('missing report content');
            const sizes=pages.map((p,i)=>{
                const foot=p.querySelector("footer").getBoundingClientRect();
                const main=p.querySelector("main").getBoundingClientRect();
                const space=Math.floor(foot.top-main.bottom);
                const margin=Math.floor(p.getBoundingClientRect().bottom-foot.bottom);
                return {page:i+1,overflow:p.scrollHeight-p.clientHeight,excess:p.scrollWidth-p.clientWidth,space,margin};
            });
            return {pages:sizes,images:document.images.length}
            })()""")
            )
            result["layout"] = check
            if any(
                ds.integer(r["overflow"]) > 1
                or ds.integer(r["excess"]) > 1
                or ds.number(r["space"]) < -1
                or ds.number(r["margin"]) < 33
                for r in ds.rows(check["pages"])
            ):
                raise ValueError("Report clipping " + str(check))
            for number, rect in enumerate(
                ds.rows(
                    evaluate("""[...document.querySelectorAll('.sheet')].map(p=>{
                    const {x,y,width,height}=p.getBoundingClientRect();
                    return {x,y,width,height,scale:1};
                })""")
                ),
                start=1,
            ):
                sheet = send(
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "fromSurface": True,
                        "clip": rect,
                        "captureBeyondViewport": True,
                    },
                )
                write(f"page-{number:02d}.png", sheet["data"])
            pdf = send(
                "Page.printToPDF",
                {
                    "printBackground": True,
                    "preferCSSPageSize": True,
                    "displayHeaderFooter": False,
                    "generateTaggedPDF": True,
                },
            )
            write("research-report.pdf", pdf["data"])
        elif fields:
            check_js = (
                Path(__file__).with_name("fields_check.js").read_text(encoding="utf-8")
            )
            reviews = {}
            for f in ("poisson", "heat", "transport"):
                page = ds.obj(evaluate(check_js.replace("FIELD_FAMILY", repr(f))))
                reviews[f] = page
                photo = send(
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "fromSurface": True,
                        "captureBeyondViewport": True,
                        "clip": {
                            "x": 0,
                            "y": 0,
                            "width": width,
                            "height": ds.integer(page["height"]),
                            "scale": 1,
                        },
                    },
                )
                write(f"{f}-{width}.png", photo["data"])
            result[str(width)] = reviews
            evaluate(
                "(()=>{document.getElementById('showError').click();return true})()"
            )
        else:
            result[str(width)] = evaluate(CHECK_EXPLORER)
        screenshot = send(
            "Page.captureScreenshot", {"format": "png", "fromSurface": True}
        )
        write(f"preview-{width}.png", screenshot["data"])
    return result


def review(
    browser: Path,
    document: Path,
    output: Path,
    *,
    report: bool = False,
    fields: bool = False,
) -> ds.Record:
    args = chromium(browser, document)
    errors: list[str] = []
    output.mkdir(mode=0o700)
    with (
        (output / "browser.log").open("xb") as log,
        subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
        ) as proc,
    ):
        try:
            call = _connection(proc, errors)
            version = call("Browser.getVersion")
            create = call("Target.createTarget", {"url": "about:blank"})
            attach = call(
                "Target.attachToTarget",
                {"targetId": create["targetId"], "flatten": True},
            )
            result = _inspect(
                call, ds.text(attach["sessionId"]), output, report, fields
            )
            if errors:
                raise RuntimeError(errors)
            result.update(
                browser=version["product"],
                document_sha256=sha(document),
                exceptions=errors,
            )
            ds.write_json(output / "inspection.json", result)
            return result
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("output")
    parser.add_argument("--browser", required=True, type=Path)
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--report", action="store_true")
    kind.add_argument("--fields", action="store_true")
    args = parser.parse_args()
    print(
        ds.encode(
            review(
                args.browser,
                args.document,
                private_root(args.output),
                report=args.report,
                fields=args.fields,
            )
        )
        .decode()
        .strip()
    )
