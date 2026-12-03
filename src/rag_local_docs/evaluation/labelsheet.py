"""Markdown sheet for the human groundedness labels. The judge verdict is hidden on purpose,
so the human label is independent (otherwise kappa measures anchoring, not agreement)."""

from ..chunking import Chunk


def labelling_sheet(results: dict, chunks: dict[str, Chunk], questions: dict[str, dict]) -> str:
    lines = [
        "# Groundedness labelling sheet",
        "",
        "For each item: read the answer, then the retrieved chunks. Write in `eval/labels.jsonl`:",
        '`{"id": "q001", "human_grounded": true}`  (see LABELLING-GUIDE.md, part 2).',
        "",
    ]
    for row in results["items"]:
        if row.get("abstained") or "answer" not in row:
            continue
        q = questions.get(row["id"], {})
        lines += [
            f"## {row['id']} ({row['type']})",
            f"**Question:** {q.get('question', '?')}",
            "",
            f"**System answer:** {row['answer']}",
            "",
            "**Retrieved chunks:**",
        ]
        for cid in row["retrieved_ids"]:
            c = chunks.get(cid)
            if c:
                lines += [
                    f"- `{cid}` ({c.title} > {c.heading})",
                    "  > " + c.text.replace("\n", "\n  > "),
                ]
        lines += ["", "Grounded? [ ] yes  [ ] no", ""]
    return "\n".join(lines)
