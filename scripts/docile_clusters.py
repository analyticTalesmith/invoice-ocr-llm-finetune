"""Aggregate-only layout-cluster overlap between DocILE train and val. Prints counts, never content."""
import json
from collections import Counter
from pathlib import Path

from docile.dataset import Dataset

from counts_only import run_counts_only

ROOT = Path("data/docile")


def cluster_counts(split):
    return Counter(doc.annotation.cluster_id for doc in Dataset(split, ROOT, load_ocr=False))


def main():
    train, val = cluster_counts("train"), cluster_counts("val")
    seen_in_train = {c: train.get(c, 0) for c in val}
    bands = Counter()
    for c, n in val.items():
        k = seen_in_train[c]
        band = "0 (unseen layout)" if k == 0 else "1-3" if k <= 3 else "4-20" if k <= 20 else ">20"
        bands[band] += n
    sizes = sorted(train.values(), reverse=True)
    print(json.dumps({
        "train_docs": sum(train.values()), "train_clusters": len(train),
        "val_docs": sum(val.values()), "val_clusters": len(val),
        "val_docs_by_train_examples_of_their_layout": dict(bands),
        "train_cluster_size": {"top10_share": round(sum(sizes[:10]) / sum(sizes), 3),
                               "singletons": sum(1 for s in sizes if s == 1),
                               "max": sizes[0], "median": sizes[len(sizes) // 2]},
    }, indent=1))


if __name__ == "__main__":
    run_counts_only(main)
