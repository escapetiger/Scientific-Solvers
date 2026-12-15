"""Freeze and execute the private development study, always sequentially."""

import argparse
import fcntl
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from study.protocol import freeze, private_root, sha, sources, timestamp, verify
from study.sandbox import read, request, run_worker


def timestamps(folder: Path) -> dict[str, str]:
    return {f.name: sha(f) for f in sorted(folder.iterdir())}


def _publish(path: Path, data: ds.Record) -> str:
    """Publish a complete file exclusively, preserving any interrupted staging."""
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{os.urandom(4).hex()}.partial"
    )
    with temporary.open("xb") as stream:
        stream.write(ds.encode(data))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.chmod(0o400)
    os.link(temporary, path)
    temporary.unlink()
    return sha(path)


def receipt(
    folder: Path,
    case: ds.Record,
    entry: ds.Record,
    process: ds.Record,
    previous: str,
    policy: str,
    cpu: int,
) -> ds.Record:
    """Seal all raw bytes, preserving incomplete attempts without retrying."""
    output = folder / "worker"
    provider = (
        read(output / "provider.json") if (output / "provider.json").exists() else None
    )
    if provider is not None and (
        provider["request_sha256"] != ds.digest(ds.encode(case))
        or provider["policy_sha256"] != policy
        or provider["affinity"] != [cpu]
        or provider["offline_modules_visible"] is not False
    ):
        raise ValueError("Worker input or mount discrepancy")
    artifacts = timestamps(output)
    rows = []
    for label in ds.items(case["repeats"]):
        name = ds.text(label)
        result = output / f"{name}.end"
        if result.exists():
            item = read(result)
            if (
                item["sha256"] != artifacts.get(f"{name}.json.zst")
                or provider is None
                or not (output / f"{name}.start").is_file()
                or ds.number(item["query_seconds"]) > 30
                or ds.integer(item["peak_bytes"]) > 2**31
            ):
                raise ValueError("Invalid trial cost or hash")
            rows.append(
                {"repeat": name, "returned": True, "execution": item["execution"]}
            )
        else:
            started = (output / f"{name}.start").exists()
            timeout = started and (process.get("outer_timeout") or process.get("alarm"))
            rows.append(
                {
                    "repeat": name,
                    "returned": False,
                    "execution": "TIMED_OUT" if timeout else "FAILED",
                    "cause": "interrupted during attempt"
                    if started
                    else "not reached after interruption",
                }
            )
    complete = (
        process.get("exit_code") == 0
        and (output / "done.json").is_file()
        and all(r["returned"] for r in rows)
    )
    if complete and ds.integer(read(output / "done.json")["peak_bytes"]) > 2**31:
        raise MemoryError("Worker exceeded the peak budget")
    return {
        "entry": entry,
        "previous_sha256": previous,
        "completed_utc": timestamp(),
        "artifacts": artifacts,
        "request_sha256": ds.digest(ds.encode(case)),
        "worker_completed": complete,
        "process": process,
        "rows": rows,
    }


def verify_unit(
    folder: Path, entry: ds.Record, case: ds.Record, previous: str
) -> tuple[str, ds.Record]:
    if folder.is_symlink() or (folder / "worker").is_symlink():
        raise ValueError("Unexpected unit path")
    digest = sha(folder / "receipt.json")
    record = read(folder / "receipt.json")
    if (
        record["previous_sha256"] != previous
        or record["entry"] != entry
        or record["request_sha256"] != ds.digest(ds.encode(case))
        or record["artifacts"] != timestamps(folder / "worker")
        or [a["repeat"] for a in ds.rows(record["rows"])] != case["repeats"]
    ):
        raise ValueError(f"Damaged or reordered trial {entry['unit']}")
    return digest, record


def dispatch(
    path: Path, digest: str, *, resume: bool = False, maximum: int | None = None
) -> ds.Record:
    if (path / "completed.json").exists():
        raise FileExistsError("Study already closed")
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("Invalid unit budget")
    header, pool, plan = verify(path, digest)
    index = {g["group_id"]: g for g in pool}
    cpu = ds.integer(ds.obj(header["environment"])["pinned_cpu"])
    limits = ds.obj(header["limits"])
    boundary = ds.integer(limits["wall_seconds"])
    capacity = ds.integer(limits["bytes"])
    pilot = header["scope"] == "pilot"
    previous = digest
    with (path / "writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = perf_counter()
        seconds = 0.0
        spent = 0.0
        jobs = 0
        interrupted = 0
        counts: Counter[str] = Counter()
        observed: dict[str, list[float]] = {}
        for i, entry in enumerate(plan):
            group = index[entry["group"]]
            method = ds.text(entry["method"])
            fault = entry["intervention"]
            case = request(group, method, None if fault is None else ds.text(fault))
            folder = path / "units" / f"{i:06}"
            existing = folder.exists()
            if existing and not resume:
                raise FileExistsError(
                    "Existing unit. Verify the study and explicitly resume"
                )
            if existing and (folder / "receipt.json").exists():
                previous, record = verify_unit(folder, entry, case, previous)
                seconds += ds.number(ds.obj(record["process"])["seconds"])
            else:
                if maximum is not None and jobs >= maximum:
                    return {
                        "sealed": i,
                        "new": jobs,
                        "attempts": counts.total(),
                        "head": previous,
                    }
                if seconds + perf_counter() - active >= boundary or spent >= capacity:
                    raise RuntimeError(
                        "Resource cap reached. Preserve the completed prefix"
                    )
                if sources(pilot=pilot) != header["software"]:
                    raise ValueError("Source drift during execution")
                if existing:
                    if folder.is_symlink() or (folder / "worker").is_symlink():
                        raise ValueError("Invalid interrupted unit")
                    (folder / "worker").mkdir(mode=0o700, exist_ok=True)
                    process: ds.Record = {
                        "exit_code": None,
                        "interrupted": True,
                        "seconds": 0.0,
                    }
                else:
                    folder.mkdir(mode=0o700)
                    (folder / "worker").mkdir(mode=0o700)
                    ds.write_json(
                        folder / "intent.json",
                        {
                            "entry": entry,
                            "previous_sha256": previous,
                            "started_utc": timestamp(),
                        },
                    )
                    process = run_worker(folder / "worker", case, cpu)
                    jobs += 1
                record = receipt(
                    folder,
                    case,
                    entry,
                    process,
                    previous,
                    ds.text(header["policy_sha256"]),
                    cpu,
                )
                previous = _publish(folder / "receipt.json", record)
                if not record["worker_completed"] and not existing:
                    raise RuntimeError(
                        f"Unit {i} interrupted. Retained all evidence. Check before resuming"
                    )
            interrupted += int(not record["worker_completed"])
            spent += (
                sum(f.stat().st_size for f in (folder / "worker").iterdir())
                + (folder / "receipt.json").stat().st_size
            )
            counts.update(ds.text(row["execution"]) for row in ds.rows(record["rows"]))
            key = ds.text(group["benchmark"]) + "-" + method
            observed.setdefault(key, []).append(
                ds.number(ds.obj(record["process"])["seconds"])
            )
            if i < 3 or (i + 1) % (6 if pilot else 64) == 0 or i + 1 == len(plan):
                print(
                    timestamp(),
                    i + 1,
                    "/",
                    len(plan),
                    counts.total(),
                    "attempts",
                    round(seconds + perf_counter() - active, 1),
                    "s",
                    spent,
                    "bytes",
                    dict(counts),
                    flush=True,
                )
        if counts.total() != header["attempts"] or spent > capacity:
            raise RuntimeError("Attempt count or storage discrepancy")
        if len(list((path / "units").iterdir())) != len(plan):
            raise ValueError("Unexpected unit in study directory")
        summary: ds.Record = {
            "closed_utc": timestamp(),
            "freeze_sha256": digest,
            "head_sha256": previous,
            "units": len(plan),
            "interruptions": interrupted,
            "attempts": counts.total(),
            "worker_bytes_and_receipts": spent,
            "statuses": dict(counts),
            "seconds_including_dispatch": seconds + perf_counter() - active,
            "median_process_seconds": {k: median(v) for k, v in observed.items()},
        }
        _publish(path / "completed.json", summary)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "resume", "check"))
    parser.add_argument("name")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument("--digest")
    parser.add_argument("--maximum", type=int)
    args = parser.parse_args()
    directory = private_root(args.name)
    if args.action == "freeze":
        print(freeze(directory, cpu=args.cpu, pilot=args.pilot))
    elif not args.digest:
        parser.error("Provide the freeze digest")
    elif args.action == "check":
        verified, _, _ = verify(directory, args.digest)
        print(verified["scope"], verified["units"], verified["attempts"], "verified")
    else:
        report = dispatch(
            directory, args.digest, resume=args.action == "resume", maximum=args.maximum
        )
        print(ds.encode(report).decode().strip())
