"""Evaluate exported q/d towers and optional reranking on labeled matching pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def ranking_metrics(rankings, relevant, k):
    recalls, reciprocals = [], []
    for query, candidates in rankings.items():
        gold = relevant[query]
        if not gold:
            raise ValueError(f"No relevant document for query {query!r}")
        hits = [i for i, doc in enumerate(candidates[:k], 1) if doc in gold]
        recalls.append(len(hits) / len(gold))
        reciprocals.append(1 / hits[0] if hits else 0.0)
    return {f"recall@{k}": mean(recalls), f"mrr@{k}": mean(reciprocals)}


def read_pairs(path):
    pairs = defaultdict(dict)
    relevant = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        q, d = row["state"]["query"], row["state"]["document"]
        label = row.pop("targets")["relevant"]
        if type(label) is not bool or d in pairs[q]:
            raise ValueError("Expected one boolean relevance label per distinct pair")
        pairs[q][d] = row
        if label:
            relevant[q].add(d)
    if not pairs:
        raise ValueError("Expected at least one labeled pair")
    return pairs, relevant


def evaluate(args):
    import torch
    from puzuo.inference import DecisionModel

    pairs, relevant = read_pairs(args.data)
    model = DecisionModel(args.retriever, device=args.device)
    documents = list(dict.fromkeys(d for pool in pairs.values() for d in pool))

    def encode(node, texts):
        return torch.tensor(
            [
                vector
                for i in range(0, len(texts), args.batch_size)
                for vector in model.embed_tower(node, texts[i : i + args.batch_size])
            ]
        )

    queries = encode("q", list(pairs))
    vectors = dict(zip(documents, encode("d", documents), strict=True))
    rankings = {}
    for query, vector in zip(pairs, queries, strict=True):
        scores = torch.stack([vectors[d] for d in pairs[query]]) @ vector
        scores_by_doc = dict(zip(pairs[query], scores.tolist(), strict=True))
        rankings[query] = sorted(
            scores_by_doc, key=scores_by_doc.__getitem__, reverse=True
        )[: args.top_k]
    report = {
        "queries": len(pairs),
        "documents": len(documents),
        "shortlist": args.top_k,
        "retrieval": ranking_metrics(rankings, relevant, args.k),
    }
    if args.reranker:
        del model
        reranker = DecisionModel(args.reranker, device=args.device)
        for q, docs in rankings.items():
            results = reranker.predict_batch(
                [pairs[q][d] for d in docs], max_batch_size=args.batch_size
            )
            scores_by_doc = {
                d: result["answers"]["relevant"]["probability"]
                for d, result in zip(docs, results, strict=True)
            }
            rankings[q] = sorted(docs, key=scores_by_doc.__getitem__, reverse=True)
        report["reranked"] = ranking_metrics(rankings, relevant, args.k)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retriever", type=Path)
    parser.add_argument("--reranker", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "recipes/siamese-retrieval/validation.jsonl",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of retrieved documents to rerank per query",
    )
    parser.add_argument(
        "--k", type=int, default=1, help="Cutoff for recall and reciprocal rank"
    )
    args = parser.parse_args()
    if not 1 <= args.k <= args.top_k or args.batch_size < 1:
        parser.error("Require 1 <= k <= top-k and a positive batch-size")
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
