"""Download the COBRE working-memory dataset (OpenNeuro ds000115) from the public S3 bucket.

Fetches only what Paper G needs: the three N-back BOLD runs, their event files,
the T1w anatomy, and the dataset-level metadata.
"""
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

BUCKET = "https://s3.amazonaws.com/openneuro.org"
PREFIX = "ds000115/"
DEST = r"F:\ds000115\raw"
WANTED = ("_bold.nii.gz", "_events.tsv", "_T1w.nii.gz", "participants.tsv", "dataset_description.json")
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys():
    keys, token = [], None
    while True:
        url = f"{BUCKET}?list-type=2&prefix={PREFIX}&max-keys=1000"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        with urllib.request.urlopen(url, timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", NS):
            k = c.find("s3:Key", NS).text
            if k.endswith(WANTED):
                keys.append(k)
        truncated = root.find("s3:IsTruncated", NS).text == "true"
        if not truncated:
            break
        token = root.find("s3:NextContinuationToken", NS).text
    return keys


def fetch(key):
    rel = key[len(PREFIX):]
    out = os.path.join(DEST, rel.replace("/", os.sep))
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return key, "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(f"{BUCKET}/{key}", tmp)
            os.replace(tmp, out)
            return key, "ok"
        except Exception as e:
            err = str(e)
    return key, f"FAIL {err}"


def main():
    keys = list_keys()
    print(f"files to fetch: {len(keys)}", flush=True)
    done = fail = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, k) for k in keys]
        for f in as_completed(futures):
            k, status = f.result()
            done += 1
            if status.startswith("FAIL"):
                fail += 1
                print("FAIL", k, status, flush=True)
            if done % 50 == 0:
                print(f"progress {done}/{len(keys)}  failures {fail}", flush=True)
    print(f"finished: {done} files, {fail} failures", flush=True)


if __name__ == "__main__":
    main()
