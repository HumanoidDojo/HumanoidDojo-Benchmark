#!/usr/bin/env python3
"""Resume and verify the six official RoboCasa asset archives before extraction."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile
import time
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile, is_zipfile


# These are the current official box_links_assets.json values, independently
# pinned so an arbitrary --links file cannot redirect downloads to another host.
OFFICIAL_LINKS = {
    "textures": "https://utexas.box.com/s/4i85ileasdvstmlln5sbvzptz7keuoy1",
    "generative_textures": "https://utexas.box.com/s/ebaad09k82tmfmlq6ohdkmrh8izl9vn5",
    "fixtures_lightwheel": "https://utexas.box.com/s/idbncsadpnaz1jfl4i6m8qejawk7p9pi",
    "objaverse": "https://utexas.box.com/s/03eionyo8fk3a9dsksq9jb8du5lqfw8h",
    "aigen_objs": "https://utexas.box.com/s/nwi1vrn5pgbo95kushkasa3nx1i012ff",
    "objects_lightwheel": "https://utexas.box.com/s/vckqvvkh1z8t69k8qcpcmee6k66stii4",
}

# Mirrors robocasa.scripts.download_kitchen_assets.DOWNLOAD_ASSET_REGISTRY.
# Official extraction is into destination.parent, NOT destination.
ASSETS = {
    "tex": ("textures", "textures"),
    "tex_generative": ("generative_textures", "generative_textures"),
    "fixtures_lw": ("fixtures_lightwheel", "fixtures"),
    "objs_objaverse": ("objaverse", "objects/objaverse"),
    "objs_aigen": ("aigen_objs", "objects/aigen_objs"),
    "objs_lw": ("objects_lightwheel", "objects/lightwheel"),
}


def log(message):
    print(message, flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quarantine(path):
    if path.exists():
        target = path.with_name(path.name + f".invalid-{time.time_ns()}")
        path.replace(target)
        log(f"  Preserved unusable cache as {target.name}")


def official_url(links, key):
    link = links.get(key)
    if link != OFFICIAL_LINKS[key]:
        raise ValueError(
            f"{key}: link differs from the pinned current official RoboCasa link; "
            "review upstream box_links_assets.json before updating this helper"
        )
    parsed = urlsplit(link)
    return f"https://utexas.box.com/shared/static/{parsed.path.rsplit('/', 1)[1]}.zip"


def check_members(archive, destination):
    """Validate names/types/root layout and existing paths without extracting."""
    parent = destination.parent.resolve()
    expected_root = destination.name
    members = []
    seen = set()
    roots = set()
    files = []
    total_bytes = 0
    for member in archive.infolist():
        name = member.filename
        raw_name = getattr(member, "orig_filename", name)
        path = PurePosixPath(name)
        if (
            not name or "\x00" in raw_name or "\\" in name or path.is_absolute()
            or ".." in path.parts or any(":" in part for part in path.parts)
        ):
            raise ValueError(f"Unsafe archive member: {raw_name!r}")
        if not path.parts:
            continue
        mode = (member.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(mode)
        if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError(f"Unsupported archive member type: {name!r}")
        if member.flag_bits & 1:
            raise ValueError(f"Encrypted archive member: {name!r}")
        # Finder metadata is irrelevant and may sit outside the payload root.
        if path.parts[0] == "__MACOSX" or path.name == ".DS_Store":
            continue
        # The official Lightwheel fixture ZIP also includes a top-level README.
        # Keep such documentation in the cached archive, outside runtime assets.
        if len(path.parts) == 1 and path.name in {"README.md", "README.txt", "LICENSE", "LICENSE.txt", "LICENSE.md"}:
            continue
        roots.add(path.parts[0])
        if path.parts[0] != expected_root:
            raise ValueError(
                f"Archive root mismatch for {destination}: expected {expected_root!r}, "
                f"found {name!r}. Extraction must mirror upstream destination.parent."
            )
        normalized = path.as_posix()
        if normalized in seen:
            raise ValueError(f"Duplicate archive member: {normalized!r}")
        seen.add(normalized)
        target = parent.joinpath(*path.parts)
        resolved = target.resolve()
        if not resolved.is_relative_to(parent):
            raise ValueError(f"Archive path escapes through an existing symlink: {name!r}")
        # Reject even internal symlinks to keep extraction deterministic.
        cursor = target
        while cursor != parent:
            if cursor.is_symlink():
                raise ValueError(f"Existing symlink blocks extraction: {cursor}")
            cursor = cursor.parent
        members.append(member)
        if not member.is_dir():
            files.append({"path": normalized, "size": member.file_size})
            total_bytes += member.file_size
    if not files or roots != {expected_root}:
        raise ValueError(f"No usable {expected_root} payload found in archive")
    return members, files, total_bytes


def validate_archive(path, destination):
    log(f"  Checking ZIP paths and CRC: {path.name}")
    with ZipFile(path) as archive:
        members, files, total_bytes = check_members(archive, destination)
        broken = archive.testzip()
        if broken is not None:
            raise BadZipFile(f"CRC failure in {broken}")
    log(f"  Verified {len(files):,} files; {total_bytes / 1e9:.2f} GB uncompressed")
    return files, total_bytes


def download(url, part_path, attempts):
    """Use curl without a shell, resuming bytes already present on each attempt."""
    for attempt in range(1, attempts + 1):
        offset = part_path.stat().st_size if part_path.exists() else 0
        log(f"  Download attempt {attempt}/{attempts}, resume offset {offset / 1e9:.2f} GB")
        command = [
            "curl", "--http1.1", "--fail", "--location", "--silent", "--show-error",
            "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
            "--retry", "2", "--retry-delay", "3", "--retry-max-time", "120",
            "--continue-at", "-", "--output", str(part_path), url,
        ]
        with tempfile.TemporaryFile(mode="w+t") as errors:
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors)
            started = time.monotonic()
            last_report = started
            try:
                while process.poll() is None:
                    time.sleep(1)
                    now = time.monotonic()
                    if now - last_report >= 30:
                        size = part_path.stat().st_size if part_path.exists() else 0
                        rate = max(0, size - offset) / max(1, now - started) / 1e6
                        log(f"  Downloaded {size / 1e9:.2f} GB ({rate:.2f} MB/s this attempt)")
                        last_report = now
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
            errors.seek(0)
            error = errors.read().strip()
        if process.returncode == 0:
            return
        log(f"  curl exit {process.returncode}: {error[-1200:]}")
        if process.returncode == 33 or "cannot resume" in error.lower() or "does not seem to support byte ranges" in error.lower():
            # Box sometimes redirects to an endpoint without Range support.
            # Preserve the partial then restart from zero on the next attempt.
            quarantine(part_path)
        elif process.returncode == 22 and "416" in error:
            # A complete file retained as .part can elicit range-not-satisfiable.
            if is_zipfile(part_path):
                return
            quarantine(part_path)
        if attempt < attempts:
            time.sleep(min(10, 2 * attempt))
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}")


def ensure_archive(url, archive_path, destination, attempts):
    part_path = archive_path.with_suffix(".zip.part")
    if archive_path.exists():
        try:
            files, total_bytes = validate_archive(archive_path, destination)
            return files, total_bytes
        except (BadZipFile, OSError) as exc:
            log(f"  Cached archive failed validation: {exc}")
            quarantine(archive_path)
    # Interrupted after download but before rename: avoid requesting Range EOF.
    if part_path.exists() and is_zipfile(part_path):
        try:
            files, total_bytes = validate_archive(part_path, destination)
            part_path.replace(archive_path)
            return files, total_bytes
        except (BadZipFile, OSError) as exc:
            log(f"  Existing partial ZIP failed validation: {exc}")
            quarantine(part_path)
    for validation_attempt in range(2):
        download(url, part_path, attempts)
        try:
            files, total_bytes = validate_archive(part_path, destination)
            part_path.replace(archive_path)
            return files, total_bytes
        except (BadZipFile, OSError) as exc:
            log(f"  Downloaded archive failed validation: {exc}")
            quarantine(part_path)
            if validation_attempt:
                raise
    raise RuntimeError("Unreachable archive validation state")


def extracted_files_match(parent, files):
    for item in files:
        path = parent / item["path"]
        if not path.is_file() or path.is_symlink() or path.stat().st_size != item["size"]:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="RoboCasa repository root")
    parser.add_argument("--links", type=Path, help="Official box_links_assets.json file")
    parser.add_argument("--cache-dir", type=Path, help="Default: ROOT/../.robocasa-downloads")
    parser.add_argument("--type", nargs="+", choices=[*ASSETS, "all"], default=["all"])
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--download-only", action="store_true", help="Cache and verify archives; do not require sources or extract")
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    if shutil.which("curl") is None:
        parser.error("curl is required")
    root = args.root.expanduser().resolve()
    assets_root = root / "robocasa/models/assets"
    if not args.download_only and not (root / "robocasa").is_dir():
        parser.error(f"RoboCasa package directory is missing: {root / 'robocasa'}")
    links_path = args.links or assets_root / "box_links/box_links_assets.json"
    links = json.loads(links_path.read_text())
    selected = list(ASSETS) if "all" in args.type else list(dict.fromkeys(args.type))
    # Check every selected URL before creating directories or starting downloads.
    urls = {name: official_url(links, ASSETS[name][0]) for name in selected}
    cache_dir = (args.cache_dir or root.parent / ".robocasa-downloads").expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("repository_root") != str(root):
            parser.error("Cache manifest belongs to another repository; use --cache-dir")
    else:
        manifest = {"schema_version": 1, "repository_root": str(root), "assets": {}}
    for name in selected:
        _, relative_destination = ASSETS[name]
        destination = assets_root / relative_destination
        archive_path = cache_dir / f"{name}.zip"
        log(f"[{name}] {destination}")
        files, total_bytes = ensure_archive(urls[name], archive_path, destination, args.attempts)
        log("  Computing archive SHA256")
        digest = sha256_file(archive_path)
        previous = manifest["assets"].get(name, {})
        if args.download_only:
            file_manifest = cache_dir / f"{name}.files.json"
            atomic_json(file_manifest, files)
            # Preserve a previous completion record if the archive is identical.
            status = "complete" if previous.get("status") == "complete" and previous.get("sha256") == digest else "downloaded"
            manifest["assets"][name] = {
                "status": status, "url": urls[name], "shared_url": links[ASSETS[name][0]],
                "archive": str(archive_path), "sha256": digest,
                "archive_bytes": archive_path.stat().st_size,
                "destination": str(destination), "extraction_parent": str(destination.parent),
                "file_count": len(files), "uncompressed_bytes": total_bytes,
                "file_manifest": str(file_manifest), "verified_at": utc_now(),
            }
            manifest["updated_at"] = utc_now()
            atomic_json(manifest_path, manifest)
            log(f"  Cached and verified: {name}; SHA256 {digest}")
            continue
        if (
            not args.force_extract and previous.get("status") == "complete"
            and previous.get("sha256") == digest
            and extracted_files_match(destination.parent, files)
        ):
            log(f"  Already complete: {len(files):,} extracted files match manifest/archive")
            continue
        manifest["assets"][name] = {"status": "extracting", "url": urls[name], "sha256": digest}
        atomic_json(manifest_path, manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        log(f"  Extracting into {destination.parent} (archive already includes {destination.name}/)")
        with ZipFile(archive_path) as archive:
            members, _, _ = check_members(archive, destination)
            archive.extractall(destination.parent, members=members)
        if not extracted_files_match(destination.parent, files):
            raise RuntimeError(f"Extracted-file verification failed for {name}")
        file_manifest = cache_dir / f"{name}.files.json"
        atomic_json(file_manifest, files)
        manifest["assets"][name] = {
            "status": "complete", "url": urls[name], "shared_url": links[ASSETS[name][0]],
            "archive": str(archive_path), "sha256": digest,
            "archive_bytes": archive_path.stat().st_size,
            "destination": str(destination), "extraction_parent": str(destination.parent),
            "file_count": len(files), "uncompressed_bytes": total_bytes,
            "file_manifest": str(file_manifest), "completed_at": utc_now(),
        }
        manifest["updated_at"] = utc_now()
        atomic_json(manifest_path, manifest)
        log(f"  Complete: {name}; SHA256 {digest}")
    log(f"All selected assets verified. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
