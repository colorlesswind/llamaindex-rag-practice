import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config, indexes, ingest, rag
from app.display import (
    banner,
    check_line,
    info,
    print_answer_section,
    print_channel_results,
    print_fused_results,
    section,
)
from app.models import get_llm
from app.retrieval import rrf_fuse, vector_retrieve


def main():
    started = time.time()
    banner("步骤 2 / 3 · 三路检索对比 + 混合证据交给 DeepSeek 生成带引用回答")

    section("查询配置")
    info("查询问题", config.QUERY)
    info("展示条数", f"Top {config.TOP_K}（前 {config.HIGHLIGHT_TOP_N} 条用 ★ 高亮）")
    info("RRF 融合", f"候选池各 {config.CANDIDATE_K} 条 -> 融合取 Top {config.TOP_K}，RRF k={config.RRF_K}")
    info("生成模型", config.DEEPSEEK_MODEL)

    nodes = ingest.load_nodes()
    vector_store = indexes.open_vector_store()
    vector_index = indexes.load_vector_index(vector_store)
    bm25 = indexes.BM25Index.from_persisted(nodes)

    vector_candidates = vector_retrieve(vector_index, config.QUERY, config.CANDIDATE_K)
    bm25_candidates = bm25.retrieve(config.QUERY, config.CANDIDATE_K)
    fused = rrf_fuse(
        vector_candidates,
        bm25_candidates,
        top_k=config.TOP_K,
        rrf_k=config.RRF_K,
    )

    print_channel_results(
        "① 向量检索（仅按语义相似度，Milvus Lite + BGE）",
        vector_candidates,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
        mode="vector",
    )
    print_channel_results(
        "② BM25 关键词检索（仅按词项权重，jieba 分词）",
        bm25_candidates,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
        mode="bm25",
    )
    print_fused_results(
        "③ RRF 混合检索（向量 Top10 + BM25 Top10 -> RRF 融合）",
        fused,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
    )

    llm = get_llm()
    answer, citations = rag.generate_answer(llm, config.QUERY, fused)
    print_answer_section(answer, citations, fused, config.DEEPSEEK_MODEL)

    section("基础校验")
    def top_hit_ok(results):
        return bool(results) and "会话有效期" in results[0].node.get_content()

    cited_items = [fused[n - 1] for n in citations["valid"]]
    cited_ok = any("30分钟" in item.node.get_content() for item in cited_items)
    checks = [
        (top_hit_ok(vector_candidates), "向量检索 Top1 命中“会话有效期”"),
        (top_hit_ok(bm25_candidates), "BM25 检索 Top1 命中“会话有效期”"),
        (bool(fused) and "会话有效期" in fused[0].node.get_content(), "RRF 融合 Top1 命中“会话有效期”"),
        (any("30分钟" in r.node.get_content() for r in fused), "混合证据包含“登录会话的有效期是30分钟”"),
        (bool(citations["valid"]) and not citations["invalid"], "回答包含合法引用编号"),
        (cited_ok, "被引用的来源包含“30分钟”的会话有效期分块"),
    ]
    for ok, label in checks:
        check_line(ok, label)

    banner(f"查询对比完成（总耗时 {time.time() - started:.1f}s）")
    if not all(ok for ok, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
