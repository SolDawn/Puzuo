"""Classification diagnostics. A set of acceptable targets counts as one decision."""

from collections import Counter
from itertools import groupby


def ranking(rows):
    """Integrate a threshold sweep. Equal scores enter the curve together."""
    positive = sum(flag for _, flag in rows)
    negative = len(rows) - positive
    if not positive or not negative:
        return {}
    tp = fp = 0
    roc = [[0.0, 0.0]]
    pr = [[0.0, 1.0]]
    auc = ap = 0.0
    for _, block in groupby(sorted(rows, reverse=True), key=lambda x: x[0]):
        for _, flag in block:
            tp += flag
            fp += 1 - flag
        x, y = fp / negative, tp / positive
        precision = tp / (tp + fp)
        auc += (x - roc[-1][0]) * (roc[-1][1] + y) / 2
        ap += (y - pr[-1][0]) * precision
        roc.append([x, y])
        pr.append([y, precision])
    return {"roc_auc": auc, "pr_auc": ap, "roc": roc, "pr": pr}


def calibration(rows, bins=10):
    buckets = [[0, 0.0, 0] for _ in range(bins)]
    for value, hit in rows:
        bucket = buckets[min(bins - 1, int(value * bins))]
        bucket[0] += 1
        bucket[1] += value
        bucket[2] += hit
    error = sum(abs(total - correct) for _, total, correct in buckets)
    return {
        "ece": error / max(1, len(rows)),
        "calibration": [
            {
                "lower": i / bins,
                "count": n,
                "confidence": total / n if n else None,
                "accuracy": correct / n if n else None,
            }
            for i, (n, total, correct) in enumerate(buckets)
        ],
    }


def classification(probabilities, targets, counts):
    matrix: Counter[tuple[int, int]] = Counter()
    confidence = []
    binary = []
    width = max(counts, default=0)
    ambiguous = 0
    for probs, truth, n in zip(probabilities, targets, counts, strict=True):
        pred = max(range(n), key=probs.__getitem__)
        confidence.append((probs[pred], truth[pred]))
        if sum(truth) != 1:
            ambiguous += 1
            continue
        matrix[truth.index(True), pred] += 1
        if n == 2:
            binary.append((probs[1], truth[1]))
    result = calibration(confidence)
    result["multiple_targets"] = ambiguous
    if not matrix:
        return result
    labels = sorted({i for pair in matrix for i in pair})
    classes = []
    for i in labels:
        support = sum(matrix[i, j] for j in labels)
        predicted = sum(matrix[j, i] for j in labels)
        precision = matrix[i, i] / max(1, predicted)
        recall = matrix[i, i] / max(1, support)
        classes.append(
            {
                "index": i,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": 2 * matrix[i, i] / max(1, predicted + support),
            }
        )
    result["classes"] = classes
    result["confusion"] = [[matrix[i, j] for j in labels] for i in labels]
    for metric in ("precision", "recall", "f1"):
        result[metric] = result["macro_" + metric] = sum(
            c[metric] for c in classes
        ) / len(classes)
        result["weighted_" + metric] = sum(
            c[metric] * c["support"] for c in classes
        ) / sum(matrix.values())
    if width == 2:
        result.update(ranking(binary))
    return result


def curve(points, title):
    from html import escape

    path = " ".join(f"{12 + x * 196:.2f},{116 - y * 104:.2f}" for x, y in points)
    return f'<figure><figcaption>{escape(title)}</figcaption><svg viewBox="0 0 220 130"><path d="M12 12V116H208" fill="none" stroke="#91aba4"/><polyline points="{path}" stroke="#087860" fill="none" stroke-width="2"/></svg></figure>'


def html_report(report):
    from html import escape

    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Puzuo • Evaluation</title>
<style>body{max-width:1080px;padding:4vw;margin:auto;background:#f1f5f1;color:#163f36;font:16px/1.55 system-ui}article{padding:24px;margin:16px 0;background:white;border-radius:18px;overflow:auto}section{display:flex;flex-wrap:wrap;gap:16px}b{display:block;font-size:1.4em;font-variant-numeric:tabular-nums}small{color:#476c63;text-transform:uppercase;letter-spacing:.1em}figure{margin:16px 0;width:230px}td,th{padding:6px 14px;text-align:right;background:#e7f5f0}svg{display:block;width:100%}h1{font-weight:500}</style><body><small>PUZUO / Evaluation</small><h1>Decision quality</h1>"""
    ]
    for split, entry in report.get(
        "splits", {report.get("split", "Evaluation"): report}
    ).items():
        parts.append(f"<h2>{escape(str(split))}</h2>")
        lengths = entry.get("lengths", {})
        if lengths:
            width = max(map(int, lengths))
            height = max(lengths.values())
            parts.append(
                curve(
                    [(int(n) / width, count / height) for n, count in lengths.items()],
                    f"Length · up to {width} tokens",
                )
            )
        for name, row in entry.get("metrics", {}).items():
            parts.append(f"<article><h2>{escape(name)}</h2><section>")
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    parts.append(f"<div>{escape(key)}<b>{value:.4g}</b></div>")
            parts.append("</section><section>")
            for key, title in (("roc", "ROC"), ("pr", "Precision / recall")):
                if row.get(key):
                    parts.append(curve(row[key], title))
            if bins := row.get("calibration"):
                parts.append(
                    curve(
                        [(b["confidence"], b["accuracy"]) for b in bins if b["count"]],
                        "Confidence / accuracy",
                    )
                )
                parts.append(
                    curve(
                        [(b["lower"], b["count"] / max(1, row["count"])) for b in bins],
                        "Confidence distribution",
                    )
                )
            parts.append("</section>")
            if matrix := row.get("confusion"):
                ids = [c["index"] for c in row["classes"]]
                parts.append(
                    "<h3>Target × prediction</h3><table><tr><th></th>"
                    + "".join(f"<th>{i}</th>" for i in ids)
                    + "</tr>"
                )
                for i, values in zip(ids, matrix):
                    parts.append(
                        f"<tr><th>{i}</th>"
                        + "".join(f"<td>{v}</td>" for v in values)
                        + "</tr>"
                    )
                parts.append("</table>")
            parts.append("</article>")
    return "".join(parts) + "</body></html>"


def filter_predictions(
    paths, *, mode="wrong", task=None, label=None, minimum=0.0, maximum=1.0
):
    from contextlib import ExitStack
    import json
    from pathlib import Path

    if not paths or mode not in ("wrong", "all", "intersection", "disagreement"):
        raise ValueError("provide prediction files and a valid error filter")
    if not 0 <= minimum <= maximum <= 1:
        raise ValueError("confidence limits must satisfy 0 <= minimum <= maximum <= 1")
    if mode in ("intersection", "disagreement") and len(paths) < 2:
        raise ValueError(f"{mode} requires two or more prediction files")
    with ExitStack() as stack:
        streams = [stack.enter_context(Path(p).open(encoding="utf-8")) for p in paths]
        for lines in zip(*streams, strict=True):
            rows = [json.loads(line) for line in lines]
            first = rows[0]
            if any(
                any(
                    r.get(k) != first.get(k)
                    for k in (
                        "source_sha256",
                        "line",
                        "question_id",
                        "type",
                        "candidate_id",
                        "targets",
                    )
                )
                for r in rows
            ):
                raise ValueError(
                    "predictions must cover identical labeled questions in the same order"
                )
            confidence = max(first["probabilities"].values())
            tests = {
                "all": True,
                "wrong": not first["correct"],
                "intersection": all(not r["correct"] for r in rows),
                "disagreement": len({r["prediction"] for r in rows}) > 1,
            }
            if (
                tests[mode]
                and minimum <= confidence <= maximum
                and (not task or first["type"] == task)
                and (not label or label in first["targets"])
            ):
                yield {
                    **first,
                    "confidence": confidence,
                    "predictions": [r["prediction"] for r in rows],
                }
