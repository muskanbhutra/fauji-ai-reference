"""
Builds two JSONL training files from data/clean_text/*.txt:

1. data/pretrain.jsonl   - fixed-length text chunks, for continued pretraining
                           (plain next-token prediction on domain text)
2. data/sft.jsonl        - instruction/response pairs, for supervised fine-tuning
                           (heuristically extracted definitions and glossary style
                           statements, e.g. "X is defined as Y" -> Q&A)

The heuristic QA extraction is a starting point, not a finished dataset. For a
real thesis-quality SFT set, have a subject matter reviewer check a sample of
these pairs, and supplement with hand-written examples covering the specific
task types you actually want the model to perform (drafting a sitrep, explaining
an acronym, answering a doctrine question in the right register).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "data" / "clean_text"
OUT_PRETRAIN = ROOT / "data" / "pretrain.jsonl"
OUT_SFT = ROOT / "data" / "sft.jsonl"

CHUNK_WORDS = 350          # roughly 450-500 tokens per chunk
CHUNK_OVERLAP_WORDS = 50

DEFINITION_PATTERNS = [
    re.compile(r"([A-Z][A-Za-z0-9 \-/]{2,60}?)\s+is defined as\s+([^\.]{10,300}\.)"),
    re.compile(r"([A-Z][A-Za-z0-9 \-/]{2,60}?)\s+means\s+([^\.]{10,300}\.)"),
    re.compile(r"\b([A-Z]{2,6})\s+stands for\s+([^\.]{5,200}\.)"),
]


def chunk_text(text: str, chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_words
        chunk = " ".join(words[start:end])
        if len(chunk.split()) > 40:  # skip trailing scraps
            chunks.append(chunk)
        start = end - overlap
    return chunks


def extract_definitions(text: str, source: str):
    pairs = []
    for pattern in DEFINITION_PATTERNS:
        for match in pattern.finditer(text):
            term, definition = match.group(1).strip(), match.group(2).strip()
            if len(term) < 2 or len(definition) < 5:
                continue
            question = f"What is {term} in NATO/Allied doctrine terms?"
            answer = f"{term} is defined as {definition}"
            pairs.append({
                "instruction": question,
                "response": answer,
                "source": source,
            })
    return pairs


def main():
    txt_files = sorted(IN_DIR.glob("*.txt"))
    if not txt_files:
        print(f"No cleaned text found in {IN_DIR}. Run extract_text.py first.")
        return

    pretrain_records = []
    sft_records = []

    for txt_path in txt_files:
        text = txt_path.read_text(encoding="utf-8")
        source = txt_path.stem

        for chunk in chunk_text(text):
            pretrain_records.append({"text": chunk, "source": source})

        for pair in extract_definitions(text, source):
            sft_records.append(pair)

    OUT_PRETRAIN.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pretrain_records),
        encoding="utf-8",
    )
    OUT_SFT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_records),
        encoding="utf-8",
    )

    print(f"Wrote {len(pretrain_records)} pretraining chunks to {OUT_PRETRAIN}")
    print(f"Wrote {len(sft_records)} heuristic QA pairs to {OUT_SFT}")
    print(
        "\nReminder: review a sample of sft.jsonl by hand before training, "
        "and add hand-written instruction examples for the specific tasks "
        "you want the model to perform, drafting, summarizing, explaining."
    )


if __name__ == "__main__":
    main()
