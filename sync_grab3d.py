import json
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, list_repo_files
from huggingface_hub.errors import HfHubHTTPError

API_BASE = "https://grab3d.com/api/v1"
USER_AGENT = "Grab3D-Archive/1.0"
WORK_DIR = Path("tmp_grab3d")


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        print(f"ERROR: Required environment variable {name} is missing or empty.", file=sys.stderr)
        sys.exit(1)
    return val


def parse_positive_int(name: str, default: str) -> int:
    raw = os.environ.get(name, default).strip() or default
    try:
        val = int(raw)
    except ValueError:
        print(f"ERROR: {name} must be an integer, got {raw!r}.", file=sys.stderr)
        sys.exit(1)
    if val < 1:
        print(f"ERROR: {name} must be >= 1, got {val}.", file=sys.stderr)
        sys.exit(1)
    return val


def http_open_with_retry(url: str, timeout: int, retries: int = 3):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            last_err = e
            # Retry rate limits and transient server errors only
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = min(30, 2 ** attempt)
            print(f"  HTTP {e.code} for {url}, retrying in {wait}s ({attempt}/{retries})...")
            time.sleep(wait)
        except Exception as e:
            last_err = e
            if attempt == retries:
                raise
            wait = min(30, 2 ** attempt)
            print(f"  Network error for {url}: {e}, retrying in {wait}s ({attempt}/{retries})...")
            time.sleep(wait)
    raise last_err


def download(url: str, dest: Path, expected_bytes: int | None = None, timeout: int = 120) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    retries = 3
    for attempt in range(1, retries + 1):
        try:
            size = 0
            with http_open_with_retry(url, timeout=timeout, retries=1) as r, open(part, "wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
                    size += len(chunk)
            if size == 0:
                raise IOError(f"Downloaded 0 bytes from {url}")
            if expected_bytes is not None and size != expected_bytes:
                raise IOError(f"Size mismatch for {url}: got {size} bytes, expected {expected_bytes}")
            part.replace(dest)
            return size
        except urllib.error.HTTPError as e:
            part.unlink(missing_ok=True)
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = min(30, 2 ** attempt)
            print(f"  HTTP {e.code} downloading {url}, retrying in {wait}s ({attempt}/{retries})...")
            time.sleep(wait)
        except Exception as e:
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise
            wait = min(30, 2 ** attempt)
            print(f"  Error downloading {url}: {e}, retrying in {wait}s ({attempt}/{retries})...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to download {url}")


def fetch_json(url: str, timeout: int = 60) -> dict:
    with http_open_with_retry(url, timeout=timeout, retries=3) as r:
        return json.loads(r.read().decode("utf-8"))


def filename_from_entry(entry: dict) -> str:
    fname = (entry.get("file") or "").strip()
    if fname:
        return os.path.basename(fname)
    return os.path.basename(entry["url"].split("?")[0])


def collect_expected_downloads(slug: str, model: dict) -> list[tuple[str, str, int | None]]:
    """Return list of (hf_repo_path, download_url, expected_bytes) for one model."""
    items: list[tuple[str, str, int | None]] = []

    # 1. Full GLB(s) from model["files"]
    full_glbs = [
        f for f in (model.get("files") or [])
        if str(f.get("format", "")).lower() == "glb"
        and str(f.get("variant", "")).lower() in ("full", "")
        and f.get("url")
    ]
    for f in full_glbs:
        fname = filename_from_entry(f)
        items.append((f"models/{slug}/{fname}", f["url"], f.get("bytes")))

    # Fallback in case a future model puts a rigged GLB directly in model["files"]
    seen_urls = {url for _, url, _ in items}
    for f in (model.get("files") or []):
        fmt = str(f.get("format", "")).lower()
        var = str(f.get("variant", "")).lower()
        url = f.get("url")
        if not url or url in seen_urls:
            continue
        if ("rig" in fmt or "rig" in var) and (fmt == "glb" or url.lower().endswith(".glb")):
            fname = filename_from_entry(f)
            items.append((f"models/{slug}/rigged/{fname}", url, f.get("bytes")))
            seen_urls.add(url)

    # 2. Rigged GLB(s) from top-level model["rigged"]["files"] (actual Grab3D v1 schema)
    rigged = model.get("rigged")
    if isinstance(rigged, dict):
        for f in (rigged.get("files") or []):
            fmt = str(f.get("format", "")).lower()
            url = f.get("url")
            if not url or url in seen_urls:
                continue
            if fmt == "glb" or url.lower().endswith(".glb"):
                fname = filename_from_entry(f)
                items.append((f"models/{slug}/rigged/{fname}", url, f.get("bytes")))
                seen_urls.add(url)

        rig_origin = rigged.get("origin") or {}
        if rig_origin.get("manifestUrl"):
            items.append((f"models/{slug}/rigged/manifest.json", rig_origin["manifestUrl"], None))
        if rig_origin.get("licenseUrl"):
            items.append((f"models/{slug}/rigged/LICENSE.txt", rig_origin["licenseUrl"], None))

    # 3. Base sidecars (prefer exact origin URLs, fall back to standard /dl/<slug>/ path)
    origin = model.get("origin") or {}
    manifest_url = origin.get("manifestUrl") or f"https://grab3d.com/dl/{slug}/manifest.json"
    license_url = origin.get("licenseUrl") or f"https://grab3d.com/dl/{slug}/LICENSE.txt"
    items.append((f"models/{slug}/manifest.json", manifest_url, None))
    items.append((f"models/{slug}/LICENSE.txt", license_url, None))

    return items


def commit_operations_with_retry(
    api: HfApi,
    repo_id: str,
    operations: list[CommitOperationAdd],
    commit_message: str,
    retries: int = 8,
) -> None:
    for attempt in range(1, retries + 1):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
            )
            return
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status not in (409, 412, 429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = min(300, 5 * (2 ** (attempt - 1))) + random.uniform(0, 15)
            print(f"HF HTTP {status} committing batch, retrying in {wait}s ({attempt}/{retries})...")
            time.sleep(wait)


def flush_batch(
    api: HfApi,
    hf_repo: str,
    pending_ops: list[CommitOperationAdd],
    pending_slugs: list[str],
    pending_dirs: list[Path],
    existing: set[str],
) -> None:
    if not pending_ops:
        return
    if len(pending_slugs) == 1:
        msg = f"Archive {pending_slugs[0]}"
    else:
        msg = f"Archive {len(pending_slugs)} models ({pending_slugs[0]}..{pending_slugs[-1]})"
    print(f"Committing {len(pending_ops)} files for {len(pending_slugs)} model(s) to {hf_repo}...")
    commit_operations_with_retry(api, hf_repo, pending_ops, msg)
    for op in pending_ops:
        existing.add(op.path_in_repo)
    for d in pending_dirs:
        shutil.rmtree(d, ignore_errors=True)
    pending_ops.clear()
    pending_slugs.clear()
    pending_dirs.clear()


def main() -> int:
    hf_token = require_env("HF_TOKEN")
    hf_repo = require_env("HF_REPO")
    batch_size = parse_positive_int("BATCH_SIZE", "50")
    commit_chunk_size = parse_positive_int("COMMIT_CHUNK_SIZE", "25")
    shard_count = parse_positive_int("SHARD_COUNT", "1")
    shard_index = int(os.environ.get("SHARD_INDEX", "0") or 0)
    if not 0 <= shard_index < shard_count:
        print("ERROR: SHARD_INDEX must be between 0 and SHARD_COUNT-1.", file=sys.stderr)
        return 1
    refresh_meta = os.environ.get("REFRESH_META", "false").strip().lower() in ("1", "true", "yes")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=hf_token)

    print(f"Ensuring private dataset repo exists: {hf_repo}")
    api.create_repo(repo_id=hf_repo, repo_type="dataset", private=True, exist_ok=True)

    print("Listing existing files in HF repo...")
    existing = set(list_repo_files(repo_id=hf_repo, repo_type="dataset", token=hf_token))
    print(f"Found {len(existing)} existing files in {hf_repo}.")

    # Fetch models.json and kits.json once each to local cache
    models_path = WORK_DIR / "models.json"
    kits_path = WORK_DIR / "kits.json"

    print("Fetching Grab3D models.json index...")
    download(f"{API_BASE}/models.json", models_path, timeout=120)
    print("Fetching Grab3D kits.json index...")
    download(f"{API_BASE}/kits.json", kits_path, timeout=60)

    # Upload meta files if missing (or REFRESH_META=true)
    meta_ops: list[CommitOperationAdd] = []
    for name, local in (("models.json", models_path), ("kits.json", kits_path)):
        repo_path = f"meta/{name}"
        if refresh_meta or repo_path not in existing:
            meta_ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local)))
    if meta_ops and shard_index == 0:
        print(f"Uploading {len(meta_ops)} index file(s) to meta/...")
        commit_operations_with_retry(api, hf_repo, meta_ops, "Update Grab3D meta indexes")
        for op in meta_ops:
            existing.add(op.path_in_repo)

    raw_index = json.loads(models_path.read_text(encoding="utf-8"))
    if isinstance(raw_index, dict):
        models = raw_index.get("models", raw_index.get("items", []))
    else:
        models = raw_index
    print(f"Loaded {len(models)} models from cached models.json. Target batch_size={batch_size}.")

    models = models[shard_index::shard_count]
    print(f"Shard {shard_index + 1}/{shard_count}: {len(models)} models.")

    uploaded_models = 0
    skipped_models = 0
    failed_slugs: list[str] = []
    total_files_queued = 0
    total_bytes_downloaded = 0

    pending_ops: list[CommitOperationAdd] = []
    pending_slugs: list[str] = []
    pending_dirs: list[Path] = []

    for m in models:
        if uploaded_models >= batch_size:
            break

        slug = (m.get("slug") or m.get("id") or "").strip()
        if not slug:
            continue

        # Use the full object already embedded in models.json; fetch per-model JSON only if incomplete
        detail = m
        if not detail.get("files"):
            try:
                detail = fetch_json(f"{API_BASE}/models/{slug}.json")
            except Exception as e:
                print(f"ERROR [{slug}]: failed to fetch metadata: {e}")
                failed_slugs.append(slug)
                continue

        downloads = collect_expected_downloads(slug, detail)
        has_full_glb = any(
            not repo_path.startswith(f"models/{slug}/rigged/") and repo_path.lower().endswith(".glb")
            for repo_path, _, _ in downloads
        )
        if not has_full_glb:
            print(f"ERROR [{slug}]: no full GLB URL found in metadata.")
            failed_slugs.append(slug)
            continue

        meta_repo_path = f"models/{slug}/metadata.json"
        all_expected_paths = {meta_repo_path} | {repo_path for repo_path, _, _ in downloads}
        missing_paths = all_expected_paths - existing
        if not missing_paths:
            skipped_models += 1
            continue

        stage = WORK_DIR / slug
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        model_ops: list[CommitOperationAdd] = []
        model_bytes = 0

        try:
            if meta_repo_path in missing_paths:
                meta_local = stage / "metadata.json"
                meta_local.write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8")
                model_ops.append(CommitOperationAdd(path_in_repo=meta_repo_path, path_or_fileobj=str(meta_local)))

            for repo_path, url, expected_bytes in downloads:
                if repo_path not in missing_paths:
                    continue
                rel = repo_path.removeprefix(f"models/{slug}/")
                local_file = stage / rel
                size = download(url, local_file, expected_bytes=expected_bytes, timeout=180)
                model_bytes += size
                model_ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_file)))

            pending_ops.extend(model_ops)
            pending_slugs.append(slug)
            pending_dirs.append(stage)
            uploaded_models += 1
            total_files_queued += len(model_ops)
            total_bytes_downloaded += model_bytes
            rigged_note = " (incl. rigged)" if isinstance(detail.get("rigged"), dict) else ""
            print(
                f"[{uploaded_models}/{batch_size}] Staged {slug}{rigged_note}: "
                f"{len(model_ops)} file(s), {model_bytes / (1024 * 1024):.2f} MB"
            )

            if len(pending_slugs) >= commit_chunk_size:
                flush_batch(api, hf_repo, pending_ops, pending_slugs, pending_dirs, existing)

        except Exception as e:
            print(f"ERROR [{slug}]: {e} — skipping upload so it will retry next run.")
            shutil.rmtree(stage, ignore_errors=True)
            failed_slugs.append(slug)

    flush_batch(api, hf_repo, pending_ops, pending_slugs, pending_dirs, existing)

    print(
        f"Done. Uploaded {uploaded_models} model(s) ({total_files_queued} file(s), "
        f"{total_bytes_downloaded / (1024 * 1024):.2f} MB), "
        f"skipped {skipped_models} already-complete model(s), "
        f"failed {len(failed_slugs)} model(s)."
    )
    if failed_slugs:
        print(f"Failed slugs: {', '.join(failed_slugs)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
