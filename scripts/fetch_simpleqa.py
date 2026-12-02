"""Download a public short-answer question set and write data/questions.csv (id, question, answer).
Default: OpenAI's SimpleQA test set. Check its licence and terms before use. Any CSV with
id, question, answer columns works instead."""
import csv
import sys
import urllib.request
from pathlib import Path

URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else URL
    out = Path(__file__).resolve().parents[1] / "data" / "questions.csv"
    raw = urllib.request.urlopen(url).read().decode("utf-8").splitlines()
    rows = list(csv.DictReader(raw))
    qcol = "problem" if "problem" in rows[0] else "question"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "question", "answer"])
        for i, r in enumerate(rows):
            w.writerow([i, r[qcol], r["answer"]])
    print(f"wrote {len(rows)} questions to {out}")
