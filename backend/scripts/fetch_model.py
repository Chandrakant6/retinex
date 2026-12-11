"""
Download the model files from Hugging Face into backend/checkpoints/ at build time.
Exits non-zero if anything is missing or corrupt, so a bad build never goes live.

Environment:
  MODEL_REPO        required, e.g. "yourname/retinex-dr"
  MODEL_REVISION    branch, tag or commit hash (default "main"; pin a commit in production)
  HF_TOKEN          only for private repos
  MODEL_SHA256_TFLITE / MODEL_SHA256_HEAD   optional checksums to verify the files
Render build command:
  pip install -r requirements.txt && python scripts/fetch_model.py
"""
import hashlib
import os
import sys
import urllib.request

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints")
FILES = {"model.tflite": "MODEL_SHA256_TFLITE", "head_weights.npz": "MODEL_SHA256_HEAD"}


def main():
    repo = os.environ.get("MODEL_REPO")
    if not repo:
        sys.exit("MODEL_REPO is not set")
    rev = os.environ.get("MODEL_REVISION", "main")
    base = os.environ.get("MODEL_BASE_URL") or f"https://huggingface.co/{repo}/resolve/{rev}"
    token = os.environ.get("HF_TOKEN")
    os.makedirs(OUT, exist_ok=True)

    for name, sum_var in FILES.items():
        req = urllib.request.Request(f"{base}/{name}")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        dest, tmp = os.path.join(OUT, name), os.path.join(OUT, name + ".part")
        sha = hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    sha.update(chunk)
        except Exception as e:
            sys.exit(f"failed to download {name}: {e}")
        want = os.environ.get(sum_var)
        if want and sha.hexdigest() != want.lower():
            os.remove(tmp)
            sys.exit(f"checksum mismatch for {name}: got {sha.hexdigest()}")
        os.replace(tmp, dest)
        print(f"fetched {name} ({os.path.getsize(dest) / 1e6:.1f} MB, sha256 {sha.hexdigest()[:12]}…)")


if __name__ == "__main__":
    main()
