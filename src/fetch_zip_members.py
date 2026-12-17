#!/usr/bin/env python3
"""
Download selected files from inside a remote Zenodo zip, without fetching the
whole archive (HTTP range requests via remotezip). Resumable: files already
present with the right size are skipped; Zenodo's frequent 504s are retried.

Usage (do not start the regex with '/' when running from Git Bash, it gets
rewritten into a Windows path):
    # CryoET (dataset 1): all predictions + ground truth, ~55 MB
    python src/fetch_zip_members.py \
        https://zenodo.org/api/records/24830753/files/CryoET_Synaptic_Vesicle.zip/content \
        '(segmentations|sample_groundtruth)/' data/cryoet
    # Placenta (dataset 2): ground truth + predictions of the 2 GT volumes
    python src/fetch_zip_members.py \
        https://zenodo.org/api/records/24831145/files/dataset.zip/content \
        '(sample_groundtruth/|segmentations/WL0(11|19)_)' data/placenta
"""
import sys, re, os, time
from remotezip import RemoteZip
url, pattern, dest = sys.argv[1], re.compile(sys.argv[2]), sys.argv[3]
def attempt():
    with RemoteZip(url) as z:
        sel = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX") and pattern.search(i.filename)]
        done = 0
        for i in sel:
            sub = os.path.join(dest, i.filename.split("/")[-2]); os.makedirs(sub, exist_ok=True)
            out = os.path.join(sub, os.path.basename(i.filename))
            if not (os.path.exists(out) and os.path.getsize(out) == i.file_size):
                with z.open(i) as src, open(out + ".part", "wb") as dst:
                    while chunk := src.read(1 << 22): dst.write(chunk)
                os.replace(out + ".part", out)
            done += 1
        return len(sel)
for k in range(12):
    try:
        print(attempt(), "files ->", dest); break
    except Exception as e:
        print(f"retry {k+1}: {type(e).__name__}", flush=True); time.sleep(10 * (k + 1))
else:
    sys.exit("gave up")
