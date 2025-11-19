import os
import csv
import ir_datasets
from tqdm import tqdm


def download_msmarco_document_csv(target_dir: str, subset: str = "msmarco-document"):
    """
    Downloads MSMARCO-Document and writes it to a CSV file, creating subdirectories
    that match the dataset's hierarchical path. Includes a tqdm progress bar.
    """
    dataset = ir_datasets.load(subset)

    # Split subset path, e.g., "msmarco-document/train" → ["msmarco-document", "train"]
    parts = subset.split("/")

    # Output directory: target_dir + all subset components except the final file
    # Example: /workspace/out/msmarco-document/train
    out_dir = os.path.join(target_dir, *parts[:-1]) if len(parts) > 1 else target_dir
    os.makedirs(out_dir, exist_ok=True)

    # CSV filename = last part + ".csv", e.g. "train.csv"
    filename = parts[-1] + ".csv"

    out_path = os.path.join(out_dir, filename)
    print(f"Saving CSV to: {out_path}")

    total_docs = dataset.docs_count()

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "url", "title", "body"])

        for doc in tqdm(
            dataset.docs_iter(), total=total_docs, desc=f"Processing {subset}"
        ):
            writer.writerow([doc.doc_id, doc.url, doc.title, doc.body])

    print("Done:", out_path)


if __name__ == "__main__":
    # Example
    download_msmarco_document_csv("/workspace/msmarco-output", "msmarco-document/train")
