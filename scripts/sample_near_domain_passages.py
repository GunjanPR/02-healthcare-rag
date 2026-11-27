"""Sample source passages for near-domain unanswerable questions.

    python scripts/sample_near_domain_passages.py --per-topic 3

For each of the corpus's 10 topics, takes PMC Open Access articles that match the same
search as the corpus but are NOT in it (eval/pmc_manifest.json), and picks one results
passage that reports a number. A question written from that passage is on-topic for the
corpus but cannot be answered from it, which is a harder abstention test than the original
off-topic questions. Writes eval/qa/near_domain_sources.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from healthcare_rag.config import get_settings
from healthcare_rag.ingest import MANIFEST, TOPICS, NCBIClient, doc_pmcid, is_open_license

OUT = Path("eval/qa/near_domain_sources.json")
NUMBER = re.compile(r"\d+(\.\d+)?\s?%|\b(HR|OR|RR|CI)\b")


def results_passages(doc: dict) -> list[str]:
    out = []
    for p in doc.get("passages", []):
        if p.get("infons", {}).get("section_type") != "RESULTS":
            continue
        if p.get("infons", {}).get("type") != "paragraph":
            continue
        text = p.get("text", "")
        if 60 <= len(text.split()) <= 250 and NUMBER.search(text):
            out.append(text)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-topic", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    corpus = set(json.loads(MANIFEST.read_text(encoding="utf-8"))["articles"])
    ncbi = NCBIClient(get_settings())
    rng = random.Random(args.seed)
    picked = []
    for topic, query in TOPICS.items():
        # skip the top 200 by relevance, which the corpus build drew from
        candidates = [p for p in ncbi.search(query, 400)[200:] if p not in corpus]
        rng.shuffle(candidates)
        got = 0
        for i in range(0, len(candidates), 10):
            if got >= args.per_topic:
                break
            for doc in ncbi.bioc(candidates[i : i + 10]):
                pmcid = doc_pmcid(doc)
                front = doc["passages"][0]["infons"]
                if not pmcid or pmcid in corpus or not is_open_license(front.get("license", "")):
                    continue
                passages = results_passages(doc)
                if not passages:
                    continue
                picked.append(
                    {
                        "topic": topic,
                        "pmcid": pmcid,
                        "title": doc["passages"][0].get("text", ""),
                        "passage": rng.choice(passages),
                    }
                )
                got += 1
                if got >= args.per_topic:
                    break
        print(f"{topic}: {got}")
    OUT.write_text(json.dumps(picked, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(picked)} passages)")


if __name__ == "__main__":
    main()
