"""Download a balanced, real paired sample from the public CrisisMMD viewer."""
import argparse
import concurrent.futures
import json
import random
import time
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API = "https://datasets-server.huggingface.co/rows"
BASE = "https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/main/"
CLASSES = {0: "No damage", 1: "Mild", 2: "Severe"}


def read_rows():
    rows, total, offset = [], None, 0
    while total is None or offset < total:
        url = API + "?" + urlencode({"dataset": "QCRI/CrisisMMD", "config": "damage", "split": "train", "offset": offset, "length": 100})
        for attempt in range(7):
            try:
                with urlopen(Request(url, headers={"User-Agent": "FloodWatch-research-demo/1.0"}), timeout=45) as response:
                    page = json.load(response)
                break
            except HTTPError as error:
                if error.code != 429 or attempt == 6:
                    raise
                delay = min(60, 5 * (2 ** attempt))
                print(f"Dataset viewer rate limited; retrying in {delay}s", flush=True)
                time.sleep(delay)
        time.sleep(0.25)
        total = page["num_rows_total"]
        rows.extend(item["row"] for item in page["rows"])
        offset += len(page["rows"])
    return rows


def download(row, image_root):
    rel = PurePosixPath(row["image_path"])
    target = image_root.joinpath(*rel.parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1000:
        return row, target
    url = BASE + str(rel)
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "FloodWatch-research-demo/1.0"}), timeout=60) as response:
                data = response.read()
            if len(data) < 1000:
                raise ValueError("response too small to be a usable image")
            target.write_bytes(data)
            return row, target
        except (HTTPError, URLError, TimeoutError, ValueError, OSError):
            if attempt == 2:
                return row, None
            time.sleep(0.5 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app_root", type=Path)
    parser.add_argument("--per-class", type=int, default=150)
    args = parser.parse_args()
    root = args.app_root.resolve()
    image_root = root / "data" / "CrisisMMD_sample"
    all_rows = read_rows()
    random.Random(4107).shuffle(all_rows)
    chosen = {idx: [] for idx in CLASSES}
    for row in all_rows:
        label = int(row["label"])
        if label in chosen and len(chosen[label]) < args.per_class:
            chosen[label].append(row)
    print("Selected rows per class:", {CLASSES[k]: len(v) for k, v in chosen.items()}, flush=True)
    candidates = [row for group in chosen.values() for row in group]
    good = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download, row, image_root) for row in candidates]
        for future in concurrent.futures.as_completed(futures):
            row, path = future.result()
            if path:
                good.append({
                    "image_path": path.relative_to(root).as_posix(),
                    "tweet_text": row["tweet_text"],
                    "label": CLASSES[int(row["label"])],
                    "event_name": row["event_name"],
                    "tweet_id": row["tweet_id"],
                })
    out = root / "data" / "multimodal_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_path", "tweet_text", "label", "event_name", "tweet_id"])
        writer.writeheader()
        writer.writerows(good)
    print("Downloaded rows per class:", {name: sum(x["label"] == name for x in good) for name in CLASSES.values()}, flush=True)
    print(f"Saved {len(good)} genuine paired examples to {out}", flush=True)
    (root / "data" / "CRISIS_MMD_LICENSE.txt").write_text(
        "CrisisMMD v2.0 sample. Dataset license: CC BY-NC-SA 4.0.\n"
        "Source: https://huggingface.co/datasets/QCRI/CrisisMMD\n"
        "The source images are social-media photographs, not satellite imagery.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
