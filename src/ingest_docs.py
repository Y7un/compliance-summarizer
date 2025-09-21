import os
from utils import (
    extract_text_from_pdf,
    extract_text_from_docx,
    extract_text_from_html,
    split_into_chunks
)


def process_file(filepath: str):
    if filepath.endswith(".pdf"):
        raw_text = extract_text_from_pdf(filepath)
    elif filepath.endswith(".docx"):
        raw_text = extract_text_from_docx(filepath)
    elif filepath.endswith(".html"):
        raw_text = extract_text_from_html(filepath)
    else:
        raise ValueError("Unsupported file format")

    # Clean & split
    chunks = split_into_chunks(raw_text)

    # Save chunks
    out_file = f"processed/{os.path.basename(filepath)}.txt"
    with open(out_file, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"[CHUNK {i + 1}]\n{chunk}\n\n")

    print(f"✅ Processed {filepath} → {len(chunks)} chunks saved at {out_file}")


if __name__ == "__main__":
    os.makedirs("processed", exist_ok=True)
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    PROCESSED_DIR = os.path.join(BASE_DIR, "processed")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    docs = os.listdir(DATA_DIR)
    for doc in docs:
        process_file(os.path.join(DATA_DIR, doc))


