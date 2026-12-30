import os
import json
import urllib.request
from pathlib import Path
from huggingface_hub import HfApi, list_repo_files

HF_TOKEN = os.environ["HF_TOKEN"]
HF_REPO = os.environ["HF_REPO"]
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50"))
API_BASE = "https://grab3d.com/api/v1"
WORK_DIR = Path("tmp_grab3d")
WORK_DIR.mkdir(exist_ok=True)

api = HfApi(token=HF_TOKEN)
api.create_repo(repo_id=HF_REPO, repo_type="dataset", private=True, exist_ok=True)

existing = set(list_repo_files(repo_id=HF_REPO, repo_type="dataset", token=HF_TOKEN))

def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Grab3D-Archive/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Grab3D-Archive/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(1024 * 1024):
            f.write(chunk)

for name in ("models.json", "kits.json"):
    if f"meta/{name}" not in existing:
        local = WORK_DIR / name
        download(f"{API_BASE}/{name}", local)
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=f"meta/{name}",
            repo_id=HF_REPO,
            repo_type="dataset",
        )
        existing.add(f"meta/{name}")

models = fetch_json(f"{API_BASE}/models.json")
if isinstance(models, dict):
    models = models.get("models", models.get("items", []))

uploaded_count = 0
for m in models:
    if uploaded_count >= BATCH_SIZE:
        break

    slug = m.get("slug") or m.get("id")
    if not slug:
        continue

    marker = f"models/{slug}/metadata.json"
    if marker in existing:
        continue

    try:
        detail = fetch_json(f"{API_BASE}/models/{slug}.json")
    except Exception as e:
        print(f"Skip {slug} (metadata error): {e}")
        continue

    stage = WORK_DIR / slug
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "metadata.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")

    files = detail.get("files", [])
    for f in files:
        fmt = str(f.get("format", "")).lower()
        variant = str(f.get("variant", "")).lower()
        url = f.get("url")
        if not url:
            continue
        if fmt == "glb" and variant in ("full", ""):
            fname = url.split("/")[-1]
            download(url, stage / fname)
        elif "rig" in fmt or "rig" in variant:
            if fmt == "glb" or url.lower().endswith(".glb"):
                fname = url.split("/")[-1]
                download(url, stage / "rigged" / fname)

    for sidecar in ("manifest.json", "LICENSE.txt"):
        try:
            download(f"https://grab3d.com/dl/{slug}/{sidecar}", stage / sidecar)
        except Exception:
            pass

    api.upload_folder(
        folder_path=str(stage),
        path_in_repo=f"models/{slug}",
        repo_id=HF_REPO,
        repo_type="dataset",
        commit_message=f"Archive {slug}",
    )
    uploaded_count += 1
    print(f"[{uploaded_count}/{BATCH_SIZE}] Uploaded {slug}")

print(f"Done. Uploaded {uploaded_count} new models this run.")
