# Git_hf_3d

Archives [Grab3D](https://grab3d.com/) CC0-1.0 3D models into a **private** Hugging Face Dataset repository (`Mitra123456/grab3d-archive`).

## What Gets Archived
- `meta/models.json` and `meta/kits.json` (downloaded once per run and cached locally)
- All **3,835 full GLB** files (`12.33 GB`) at `models/<slug>/<file>.glb`
- All **130 rigged GLB** files (`1.64 GB`) at `models/<slug>/rigged/<file>.glb`
- `metadata.json`, `manifest.json`, and `LICENSE.txt` for every model (plus `rigged/manifest.json` and `rigged/LICENSE.txt` for rigged models)

## Option 1: Run on GitHub Actions (Automated)
1. Ensure repository secret `HF_TOKEN` is saved under **Settings → Secrets and variables → Actions** with **Write** access to your Hugging Face dataset repo.
2. (Optional) Override the target dataset by setting repository variable `HF_REPO`.
3. Open **Actions → Sync Grab3D to Hugging Face → Run workflow**:
   - Start with `batch_size: 5` to verify end-to-end upload.
   - Choose `runner` (`ubuntu-24.04` default; switch to `ubuntu-22.04`, `ubuntu-latest`, `ubuntu-24.04-arm`, or `self-hosted` if a queue is backed up).
   - Runs are manual only and use one VM at a time, in 20 chunks. `batch_size` is per chunk; `200` covers everything.

## Option 2: Run Directly (Local / Google Colab / Kaggle)
Use this anytime you want zero queue wait:

```bash
git clone https://github.com/Sansmatic-Ai/Git_hf_3d.git
cd Git_hf_3d
pip install -r requirements.txt

export HF_REPO="Mitra123456/grab3d-archive"
export BATCH_SIZE="50"
read -rsp "Paste HF_TOKEN (input hidden): " HF_TOKEN && echo
export HF_TOKEN

python sync_grab3d.py
```

In **Google Colab**, run in a cell:
```python
!git clone https://github.com/Sansmatic-Ai/Git_hf_3d.git
%cd Git_hf_3d
!pip install -q -r requirements.txt

import getpass, os
os.environ["HF_TOKEN"] = getpass.getpass("HF_TOKEN: ")
os.environ["HF_REPO"] = "Mitra123456/grab3d-archive"
os.environ["BATCH_SIZE"] = "100"
!python sync_grab3d.py
```

## Notes
- Re-running is safe: the script checks every expected file path in Hugging Face and skips already-complete models (while backfilling any missing rigged GLBs or sidecars).
- Commits are batched (`COMMIT_CHUNK_SIZE=25` by default) to respect Hugging Face commit rate limits.
- Temporary model folders are deleted immediately after each batch commit.
- Never commit tokens to this repository — it is public while your Hugging Face dataset remains private.
