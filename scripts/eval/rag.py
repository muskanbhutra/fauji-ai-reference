"""
Simple offline retriever (BM25 keyword search) over the document chunks.

No internet, no GPU, no extra packages: works on the air-gapped server too.
Index = every chunk of data/pretrain_all.jsonl + data/pretrain_all_val.jsonl (the whole library).

Used by run_exam.py --rag. Quick manual test:
    python scripts/eval/rag.py "What does JFACC stand for?"
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict

from evalcommon import ROOT, md5

FILES = [ROOT / "data" / "pretrain_all.jsonl", ROOT / "data" / "pretrain_all_val.jsonl"]
STOP = set("""a an the of and or to in on for by with as at from is are was were be been it its this that these those
which who whom what when where why how does do did not no can could should would will shall may might must about into
than then there their they them he she his her we our you your i me my according under over per also such any all
""".split())
K1, B = 1.5, 0.75
MAX_CHARS = 3500           # per excerpt given to the model

# Names the library knows: publication numbers ("AFI 21-204", "AJP-3.3") and acronyms (4-8 capital letters).
# Filled when the Retriever is built. If a question names one that appears NOWHERE in the library, rag_prompt adds a
# note saying so, and the model is told to answer that it has no information instead of guessing.
PUB_RE = re.compile(r"\b([A-Z]{2,7})[ -]?(\d{1,3}(?:[-.]\d+)+)\b")
ACR_RE = re.compile(r"\b[A-Z]{4,8}\b")
LIB_TERMS: set[str] = set()


DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"} | {"\u00a0": " "})


def _pubs(text: str) -> set[str]:
    """Publication numbers, with typographic dashes and non-breaking spaces normalised
    (so "AFI 10\u20133901" in a PDF matches "AFI 10-3901" in a question)."""
    return {f"{a} {b}" for a, b in PUB_RE.findall(text.translate(DASHES))}


def unknown_terms(question: str) -> tuple[list[str], list[str]]:
    """(publication numbers, acronyms) named in the question that appear nowhere in the library."""
    if not LIB_TERMS:
        return [], []
    pubs = sorted(_pubs(question) - LIB_TERMS)
    # Acronym notes are switched off: standard terms missing from the library (e.g. BLUF in "draft a brief in BLUF
    # format") got a "not in the library" note and confused staff-writing tasks. The instruction alone already
    # handles unknown acronyms (9 of 10 fake acronyms answered correctly without a note).
    return pubs, []


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class Retriever:
    def __init__(self, files=FILES, exclude=()):
        """exclude: md5s of chunks to leave out of the index (training uses this to skip the hidden exam chunks)."""
        exclude = set(exclude)
        self.chunks, postings, self.lens = [], defaultdict(list), []
        for f in files:
            if not f.exists():
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        c = json.loads(line)
                        LIB_TERMS.update(_pubs(c["text"]), ACR_RE.findall(c["text"]))
                        h = md5(c["text"])
                        if h in exclude:
                            continue
                        tf = Counter(tokens(c["text"]))
                        i = len(self.chunks)
                        self.chunks.append({"doc_id": c.get("doc_id", ""), "text": c["text"], "md5": h})
                        self.lens.append(sum(tf.values()))
                        for t, n in tf.items():
                            postings[t].append((i, n))
        if not self.chunks:
            raise SystemExit("No chunks found (data/pretrain_all.jsonl).")
        self.postings = dict(postings)
        self.avg = sum(self.lens) / len(self.lens)
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        print(f"Retriever: {n} chunks indexed")

    def search(self, query: str, k: int = 4, skip=()) -> list[dict]:
        """Top-k chunks for the query; skip = md5s to leave out of this one search."""
        scores = defaultdict(float)
        for t in set(tokens(query)):
            for i, tf in self.postings.get(t, ()):
                scores[i] += self.idf[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.lens[i] / self.avg))
        top = [i for i in sorted(scores, key=scores.get, reverse=True) if self.chunks[i]["md5"] not in skip][:k]
        return [{**self.chunks[i], "score": round(scores[i], 2)} for i in top]


def rag_prompt(question: str, hits: list[dict]) -> str:
    """User message = library material (top-k chunks, each starting with its source line) + question
    (+ a note for any publication number or acronym that appears nowhere in the library) + the instruction.
    Style rules are in the system prompt. Used by the chatbot, run_exam.py and the training data."""
    docs = "\n\n".join(f"[{n}]\n{h['text'][:MAX_CHARS]}" for n, h in enumerate(hits, 1)) \
        or "(nothing relevant was found in the library)"
    pubs, acr = unknown_terms(question)                    # acr is always empty (see unknown_terms)
    notes = "".join(f"Note: the publication {p} does not appear anywhere in the fauji.ai library.\n" for p in pubs) \
        + "".join(f"Note: the term {a} does not appear anywhere in the fauji.ai library.\n" for a in acr)
    return (f"Library material for this question (some of it may not be relevant):\n\n{docs}"
            f"\n\n---\nQuestion: {question}\n\n" + (notes + "\n" if notes else "") +
            "Answer the question directly, in the language of an experienced Indian Armed Forces staff officer, using "
            "correct service terminology and abbreviations. Base your answer on the library material, both its "
            "facts and its reasoning, and add your own military knowledge where it helps to explain, give context "
            "or cover what the material does not; ignore material that does not fit the question. Do not refer to "
            "'the material', 'the excerpts' or 'the documents provided': the user sees the sources separately. "
            "Name a source only when you attribute a particular figure, quotation or viewpoint to it, for example "
            "'the USI Strategic Year Book 2024 assesses ...'. Where the library and your own knowledge disagree, "
            "follow the library.\n"
            "Accuracy rules:\n"
            "- If a note says a publication is not in the library, reply in one sentence that you have no information "
            "on that publication. Do not guess its contents and do not describe other publications instead.\n"
            "- If a note says a term is not in the library, explain it only if it is a standard military term that "
            "you know with certainty; otherwise reply in one sentence that you have no information on it.\n"
            "- Never invent specific facts such as names, numbers, dates or unit details. If the answer needs one and "
            "you are not sure of it, say that you do not have that information.")


if __name__ == "__main__":
    r = Retriever()
    for h in r.search(" ".join(sys.argv[1:]) or "What does JFACC stand for?"):
        print(f"\n--- {h['doc_id']}  (score {h['score']})\n{h['text'][:400]}")
