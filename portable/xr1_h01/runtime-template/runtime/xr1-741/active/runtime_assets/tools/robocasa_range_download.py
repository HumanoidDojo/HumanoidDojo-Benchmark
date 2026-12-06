#!/usr/bin/env python3
"""Fetch an HTTPS resource in verified parallel byte ranges, preserving a prefix."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit


class EntityChangedError(RuntimeError):
    pass


def log(message):
    print(message, flush=True)


def atomic_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_final_headers(path):
    # curl -D contains proxy and redirect responses as well as the final one.
    # Never expose these headers: redirect Location values contain signed URLs.
    raw = path.read_bytes().decode("iso-8859-1").replace("\r\n", "\n")
    responses = []
    # Ignore an incomplete final header block (e.g. connection dropped mid-header).
    for block in raw.split("\n\n")[:-1]:
        lines = block.splitlines()
        if not lines or not re.match(r"^HTTP/\S+ \d{3}(?: |$)", lines[0]):
            continue
        status = int(lines[0].split()[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()
        responses.append((status, headers))
    if not responses:
        raise RuntimeError("Missing HTTP response headers")
    return responses[-1]


def validate_response(headers_path, data_path, start, end, entity=None, allow_partial=False):
    status, headers = parse_final_headers(headers_path)
    if status != 206:
        if status == 200 and entity and entity.get("if_range"):
            raise EntityChangedError("Range was ignored; resource may have changed (HTTP 200)")
        raise RuntimeError(f"Expected HTTP 206 for byte range; received HTTP {status}")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("content-range", ""))
    if not match:
        raise RuntimeError("Missing or malformed Content-Range")
    actual_start, actual_end, total = map(int, match.groups())
    if (actual_start, actual_end) != (start, end) or total <= end:
        raise RuntimeError("Content-Range does not match the requested range")
    received = data_path.stat().st_size
    expected = end - start + 1
    if (not 0 < received <= expected) or (not allow_partial and received != expected):
        raise RuntimeError("Downloaded range has an incorrect byte length")
    content_length = headers.get("content-length")
    if content_length is not None and int(content_length) != end - start + 1:
        raise RuntimeError("Content-Length does not match the requested range")
    if headers.get("content-encoding", "identity").lower() != "identity":
        raise RuntimeError("Encoded response cannot be safely assembled as byte ranges")
    content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type.startswith("text/") or content_type in (
        "application/xhtml+xml", "application/json", "application/problem+json",
    ):
        raise RuntimeError("HTTP error/document content cannot be accepted as ZIP bytes")
    if entity:
        if total != entity["total"]:
            raise EntityChangedError("Resource length changed")
        remote_etag = headers.get("etag")
        if entity.get("etag") and entity["etag"] != remote_etag:
            raise EntityChangedError("Resource ETag changed")
        remote_date = headers.get("last-modified")
        if entity.get("last_modified") and entity["last_modified"] != remote_date:
            raise EntityChangedError("Resource Last-Modified changed")
    return {
        "total": total,
        "etag": headers.get("etag"),
        "last_modified": headers.get("last-modified"),
    }


def curl_range(url, start, end, data_path, headers_path, entity, args, cancelled, allow_partial=False):
    # Prevent stale body/header files from being adopted if this connection fails
    # before curl has opened its output paths.
    data_path.write_bytes(b"")
    headers_path.write_bytes(b"")
    command = [
        "curl", "--http1.1", "--fail", "--location", "--silent", "--show-error",
        "--noproxy", "public.boxcloud.com",
        "--proto", "=https", "--proto-redir", "=https",
        "--connect-timeout", "30", "--max-time", str(args.max_time),
        "--max-filesize", str(end - start + 1),
        "--header", "Accept-Encoding: identity",
        "--range", f"{start}-{end}", "--dump-header", str(headers_path),
        "--output", str(data_path),
    ]
    if entity and entity.get("if_range"):
        command += ["--header", "If-Range: " + entity["if_range"]]
    command.append(url)
    # Inherit the configured proxy environment; never invoke a shell.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            while process.poll() is None:
                if cancelled.wait(0.25):
                    raise RuntimeError("Cancelled after another range failed")
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if process.returncode and not allow_partial:
        # Deliberately omit curl stderr because some failures echo signed URLs.
        raise RuntimeError(f"curl exited with code {process.returncode}")
    # A timeout/connection failure can still leave a correctly identified 206
    # prefix. Validate its headers and byte bounds before accepting any bytes.
    remote = validate_response(headers_path, data_path, start, end, entity, allow_partial=allow_partial)
    if allow_partial:
        remote.update(received=data_path.stat().st_size, curl_exit=process.returncode)
    return remote


def fetch_with_retries(url, start, end, data_path, headers_path, entity, args, cancelled):
    last_error = None
    for attempt in range(1, args.attempts + 1):
        if cancelled.is_set():
            raise RuntimeError("Cancelled after another range failed")
        try:
            return curl_range(url, start, end, data_path, headers_path, entity, args, cancelled)
        except EntityChangedError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt < args.attempts:
                log(f"Range {start}-{end}: retry {attempt}/{args.attempts - 1} ({exc})")
                if cancelled.wait(min(attempt * 2, 8)):
                    raise RuntimeError("Cancelled after another range failed") from exc
    raise RuntimeError(f"Range {start}-{end} failed after {args.attempts} attempts: {last_error}")


def chunk_plan(prefix_size, total, chunk_bytes):
    start = prefix_size
    while start < total:
        # Align later chunks globally, allowing cached chunks to survive an
        # interruption halfway through append-only assembly.
        end = min(((start // chunk_bytes) + 1) * chunk_bytes, total) - 1
        yield start, end
        start = end + 1


def quarantine_paths(*paths):
    stamp = time.time_ns()
    for path in paths:
        if path.exists():
            path.replace(path.with_name(path.name + f".untrusted-{stamp}"))


def prefix_sha256(path, length):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = length
        while remaining:
            block = stream.read(min(remaining, 4 * 1024 * 1024))
            if not block:
                raise RuntimeError("Committed chunk prefix is incomplete")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def save_chunk_progress(partial, progress, start, end, entity):
    length = partial.stat().st_size
    atomic_json(progress, {
        "schema_version": 1, "start": start, "end": end, "entity": entity,
        "length": length, "sha256": sha256_file(partial),
    })
    return length


def recover_chunk_prefix(partial, headers, progress, start, end, entity):
    """Recover committed bytes or adopt an old single-request .incoming file."""
    if partial.exists() and partial.stat().st_size:
        try:
            if progress.exists():
                record = json.loads(progress.read_text())
                length = record["length"]
                if (
                    record.get("entity") != entity or record.get("start") != start
                    or record.get("end") != end or not isinstance(length, int)
                    or not 0 <= length <= end - start + 1
                    or partial.stat().st_size < length
                    or prefix_sha256(partial, length) != record.get("sha256")
                ):
                    raise RuntimeError("Committed chunk progress does not match its bytes/entity")
                if partial.stat().st_size > length:
                    # Interrupted between append and atomic metadata commit. The
                    # separate .piece file is retained and can safely be replayed.
                    with partial.open("r+b") as stream:
                        stream.truncate(length)
                        stream.flush()
                        os.fsync(stream.fileno())
            else:
                validate_response(headers, partial, start, end, entity, allow_partial=True)
                log(f"Range {start}-{end}: adopted {partial.stat().st_size:,} bytes from verified old partial")
            return save_chunk_progress(partial, progress, start, end, entity)
        except EntityChangedError:
            quarantine_paths(partial, headers, progress)
            raise
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            quarantine_paths(partial, headers, progress)
            log(f"Range {start}-{end}: quarantined unverifiable old partial")
    elif progress.exists():
        quarantine_paths(progress)
    partial.write_bytes(b"")
    return save_chunk_progress(partial, progress, start, end, entity)


def consume_piece(partial, progress, piece, piece_headers, request_path, start, end, entity):
    """Commit only a verified positive prefix of the separately requested piece."""
    committed = partial.stat().st_size
    if not piece.exists() or not piece.stat().st_size:
        return committed
    try:
        request = json.loads(request_path.read_text())
        piece_start, piece_end = request["start"], request["end"]
        if (
            request.get("entity") != entity
            or not isinstance(piece_start, int) or not isinstance(piece_end, int)
            or piece_start != start + committed or not piece_start <= piece_end <= end
        ):
            raise RuntimeError("Saved piece does not match missing chunk suffix")
        validate_response(piece_headers, piece, piece_start, piece_end, entity, allow_partial=True)
    except EntityChangedError:
        quarantine_paths(piece, piece_headers, request_path)
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        quarantine_paths(piece, piece_headers, request_path)
        return committed
    received = piece.stat().st_size
    with partial.open("ab") as target, piece.open("rb") as source:
        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
        target.flush()
        os.fsync(target.fileno())
    if partial.stat().st_size != committed + received:
        raise RuntimeError("Chunk changed unexpectedly while committing piece")
    length = save_chunk_progress(partial, progress, start, end, entity)
    # Delete only generated transfer scratch files after the metadata commit.
    for path in (piece, piece_headers, request_path):
        path.unlink(missing_ok=True)
    return length


def fetch_resumable_chunk(url, start, end, partial, headers, entity, args, cancelled):
    progress = partial.with_name(partial.name + ".progress.json")
    piece = partial.with_name(partial.name + ".piece")
    piece_headers = piece.with_name(piece.name + ".headers")
    request_path = piece.with_name(piece.name + ".request.json")
    length = recover_chunk_prefix(partial, headers, progress, start, end, entity)
    length = consume_piece(partial, progress, piece, piece_headers, request_path, start, end, entity)
    chunk_length = end - start + 1
    piece_bytes = getattr(args, "piece_mib", 2) * 1024 * 1024
    while length < chunk_length:
        piece_end = min(start + length + piece_bytes - 1, end)
        for attempt in range(1, args.attempts + 1):
            if cancelled.is_set():
                raise RuntimeError("Cancelled after another range failed; verified partial retained")
            piece_start = start + length
            atomic_json(request_path, {"start": piece_start, "end": piece_end, "entity": entity})
            error = None
            try:
                curl_range(
                    url, piece_start, piece_end, piece, piece_headers, entity, args,
                    cancelled, allow_partial=True,
                )
            except EntityChangedError:
                quarantine_paths(piece, piece_headers, request_path)
                raise
            except Exception as exc:
                error = exc
            previous_length = length
            # This also runs after network exceptions/cancellation. Headers,
            # entity, range and byte bounds must all validate before append.
            length = consume_piece(partial, progress, piece, piece_headers, request_path, start, end, entity)
            if cancelled.is_set():
                raise RuntimeError("Cancelled after another range failed; verified partial retained")
            if start + length > piece_end:
                break
            if length > previous_length:
                log(f"Range {start}-{end}: retained {length:,}/{chunk_length:,} bytes; resuming missing piece suffix")
            elif error is not None:
                log(f"Range {start}-{end}: piece attempt {attempt}/{args.attempts} failed ({error})")
            if attempt == args.attempts:
                raise RuntimeError(f"Range {start}-{end} exhausted piece retries; retained {length:,} verified bytes")
            if cancelled.wait(min(attempt * 2, 8)):
                raise RuntimeError("Cancelled after another range failed; verified partial retained")


def download_chunk(url, start, end, cache, entity, args, cancelled):
    stem = f"{start:016d}-{end:016d}"
    data = cache / f"{stem}.bin"
    metadata_path = cache / f"{stem}.json"
    if data.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata.get("entity") == entity
            and metadata.get("start") == start and metadata.get("end") == end
            and data.stat().st_size == end - start + 1
            and metadata.get("sha256") == sha256_file(data)
        ):
            return start, end, data, True
    partial = cache / f"{stem}.incoming"
    headers = cache / f"{stem}.headers"
    fetch_resumable_chunk(url, start, end, partial, headers, entity, args, cancelled)
    digest = sha256_file(partial)
    partial.replace(data)
    atomic_json(metadata_path, {"start": start, "end": end, "entity": entity, "sha256": digest})
    return start, end, data, False


def same_source(old, current):
    return all(old.get(key) == current.get(key) for key in ("url", "total", "etag", "last_modified"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Existing .zip.part prefix, or a new path")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--piece-mib", type=int, default=2, help="Maximum HTTP request size within each logical chunk")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--max-time", type=int, default=180)
    args = parser.parse_args()
    if urlsplit(args.url).scheme != "https":
        parser.error("Only HTTPS URLs are supported")
    if min(args.workers, args.chunk_mib, args.piece_mib, args.attempts, args.max_time) < 1:
        parser.error("workers/chunk-mib/piece-mib/attempts/max-time must be positive")
    if shutil.which("curl") is None:
        parser.error("curl is required")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = (args.cache_dir or output.with_name(output.name + ".ranges")).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.chmod(cache, 0o700)  # Header files may contain temporary signed redirect URLs.
    cancelled = threading.Event()
    state_path = cache / "state.json"
    started = time.monotonic()
    with output.open("a+b") as destination:
        try:
            fcntl.flock(destination.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another range downloader holds the output lock") from exc
        baseline = os.fstat(destination.fileno())
        prefix_size = baseline.st_size
        log(f"Probing resource with GET Range 0-0; preserving {prefix_size / 1e9:.3f} GB prefix")
        probe = cache / "probe.bin"
        remote = fetch_with_retries(args.url, 0, 0, probe, cache / "probe.headers", None, args, cancelled)
        entity = {"url": args.url, **remote}
        etag = entity.get("etag")
        entity["if_range"] = (
            etag if etag and not etag.startswith("W/") else entity.get("last_modified")
        )
        if state_path.exists():
            previous = json.loads(state_path.read_text())
            if not same_source(previous["entity"], entity):
                raise EntityChangedError("Cached entity differs from current resource; original prefix was preserved")
        total = entity["total"]
        if prefix_size > total:
            raise RuntimeError("Existing prefix is larger than remote resource; original prefix was preserved")
        if prefix_size:
            destination.seek(0)
            if destination.read(1) != probe.read_bytes():
                raise EntityChangedError("First prefix byte differs from remote resource")
            # Adopted prefixes predate this helper's ETag record. Check their
            # boundary bytes too; full archive CRC remains the caller's next step.
            boundary_start = max(0, prefix_size - 1024)
            boundary = cache / "prefix-boundary.bin"
            fetch_with_retries(
                args.url, boundary_start, prefix_size - 1, boundary,
                cache / "prefix-boundary.headers", entity, args, cancelled,
            )
            destination.seek(boundary_start)
            if destination.read(prefix_size - boundary_start) != boundary.read_bytes():
                raise EntityChangedError("Prefix boundary differs from remote resource; original prefix was preserved")
        plan = list(chunk_plan(prefix_size, total, args.chunk_mib * 1024 * 1024))
        state = {
            "entity": entity, "output": str(output), "prefix_bytes": prefix_size,
            "total_bytes": total, "status": "downloading", "chunk_mib": args.chunk_mib,
        }
        atomic_json(state_path, state)
        log(f"Remote {total / 1e9:.3f} GB; fetching {len(plan)} ranges with {args.workers} workers")
        downloaded = {}
        pool = ThreadPoolExecutor(max_workers=args.workers)
        futures = []
        try:
            futures = [
                pool.submit(download_chunk, args.url, start, end, cache, entity, args, cancelled)
                for start, end in plan
            ]
            verified_bytes = 0
            for index, future in enumerate(as_completed(futures), 1):
                start, end, data, cached = future.result()
                downloaded[start] = (end, data)
                verified_bytes += end - start + 1
                rate = verified_bytes / max(1, time.monotonic() - started) / 1e6
                log(f"Verified {index}/{len(plan)} ranges, {verified_bytes / 1e9:.3f} GB suffix, {rate:.2f} MB/s{' (cached)' if cached else ''}")
        except BaseException:
            cancelled.set()
            for future in futures:
                future.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        current = os.fstat(destination.fileno())
        if current.st_size != baseline.st_size or current.st_mtime_ns != baseline.st_mtime_ns:
            raise RuntimeError("Output changed during range downloads; no assembly performed")
        # No output bytes have been written before ALL suffix ranges verify.
        state["status"] = "assembling"
        atomic_json(state_path, state)
        log("All ranges verified; appending in offset order without changing the existing prefix")
        for start, end in plan:
            if os.fstat(destination.fileno()).st_size != start:
                raise RuntimeError("Output offset changed unexpectedly during assembly")
            chunk_end, data = downloaded[start]
            if chunk_end != end or data.stat().st_size != end - start + 1:
                raise RuntimeError("Verified chunk changed before assembly")
            destination.seek(0, os.SEEK_END)
            with data.open("rb") as source:
                shutil.copyfileobj(source, destination, length=4 * 1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        if os.fstat(destination.fileno()).st_size != total:
            raise RuntimeError("Assembled output length differs from remote total")
        state.update(status="complete", completed_at=datetime.now(timezone.utc).isoformat())
        atomic_json(state_path, state)
    log(f"Complete: {output} ({total:,} bytes). Cached ranges retained; run full ZIP validation next.")


if __name__ == "__main__":
    main()
