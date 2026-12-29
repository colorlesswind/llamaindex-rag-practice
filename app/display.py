import os
import sys
import unicodedata

from llama_index.core.schema import NodeWithScore

from app.retrieval import FusedResult


def _enable_windows_vt():
    if os.name == "nt" and sys.stdout.isatty():
        os.system("")


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad_label(label: str, width: int = 14) -> str:
    return label + " " * max(1, width - display_width(label))


_enable_windows_vt()
USE_COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR") is None


def paint(text: str, code: str) -> str:
    if not USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def heading_of(node) -> str:
    lines = [line.strip() for line in node.get_content().strip().splitlines() if line.strip()]
    if not lines:
        return "(无标题)"
    first = lines[0]
    if first.startswith("#"):
        return first.lstrip("#").strip() or "(无标题)"
    return first[:40]


def chapter_of(node) -> str:
    header_path = node.metadata.get("header_path") or "/"
    parents = [p for p in header_path.split("/") if p]
    heading = heading_of(node)
    if heading and (not parents or parents[-1] != heading):
        return " > ".join(parents + [heading])
    return " > ".join(parents) or heading


def snippet_of(node, limit: int = 96) -> str:
    lines = [line.strip() for line in node.get_content().strip().splitlines() if line.strip()]
    if lines and lines[0].startswith("#"):
        lines = lines[1:]
    body = " ".join(lines)
    body = " ".join(body.split())
    if not body:
        body = heading_of(node)
    if len(body) > limit:
        body = body[:limit].rstrip() + "…"
    return body


def banner(title: str):
    line = "=" * 86
    print()
    print(line)
    print(title)
    print(line)


def section(title: str):
    print()
    dashes = max(0, 82 - display_width(title))
    print(f"--- {title} " + "-" * dashes)


def info(label: str, value):
    print(f"  {_pad_label(label)}: {value}")


def _score_name(mode: str) -> str:
    return {"vector": "相似度", "bm25": "BM25分"}.get(mode, "RRF分")


def print_channel_results(
    title: str,
    results: list[NodeWithScore],
    top_k: int,
    highlight_top_n: int,
    mode: str,
):
    section(title)
    shown = results[:top_k]
    if not shown:
        print("  （无命中结果）")
        return
    for rank, item in enumerate(shown, start=1):
        highlighted = rank <= highlight_top_n
        star = " ★" if highlighted else ""
        source = item.node.metadata.get("source", "未知来源")
        head = (
            f"  #{rank}{star} {_score_name(mode)}={item.score:.4f} | "
            f"{source} | {chapter_of(item.node)}"
        )
        body = f"       {snippet_of(item.node)}"
        if highlighted:
            print(paint(head, "33;1"))
            print(paint(body, "33"))
        else:
            print(head)
            print(body)


def print_fused_results(
    title: str,
    results: list[FusedResult],
    top_k: int,
    highlight_top_n: int,
):
    section(title)
    shown = results[:top_k]
    if not shown:
        print("  （无命中结果）")
        return
    for rank, item in enumerate(shown, start=1):
        highlighted = rank <= highlight_top_n
        star = " ★" if highlighted else ""
        source = item.node.metadata.get("source", "未知来源")
        vec_part = (
            f"向量 #{item.vector_rank} ({item.vector_score:.4f})"
            if item.vector_rank is not None
            else "向量 -"
        )
        bm25_part = (
            f"BM25 #{item.bm25_rank} ({item.bm25_score:.4f})"
            if item.bm25_rank is not None
            else "BM25 -"
        )
        head = (
            f"  #{rank}{star} RRF={item.rrf_score:.5f} | {vec_part} | {bm25_part} | "
            f"{source} | {chapter_of(item.node)}"
        )
        body = f"       {snippet_of(item.node)}"
        if highlighted:
            print(paint(head, "33;1"))
            print(paint(body, "33"))
        else:
            print(head)
            print(body)


def print_answer_section(
    answer: str,
    citations: dict,
    results: list[FusedResult],
    model_name: str,
):
    section("混合检索证据 -> 真实模型生成带来源引用的回答")
    info("生成模型", model_name)
    print("  回答：")
    for line in answer.splitlines():
        print(f"    {paint(line, '36')}")
    print("  引用来源：")
    if not citations["valid"]:
        print("    （回答中未检测到有效引用编号）")
    for number in citations["valid"]:
        item = results[number - 1]
        source = item.node.metadata.get("source", "未知来源")
        print(f"    [{number}] {source} | {chapter_of(item.node)} | 节点 {item.node.node_id}")
    if citations["invalid"]:
        print(f"    （忽略越界引用编号: {citations['invalid']}）")


def check_line(ok: bool, label: str):
    tag = "PASS" if ok else "FAIL"
    text = f"  [{tag}] {label}"
    print(paint(text, "32" if ok else "31"))


def note(text: str):
    print(f"  {text}")
