import json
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
    chapter_of,
    check_line,
    info,
    note,
    print_answer_section,
    print_channel_results,
    print_fused_results,
    section,
    snippet_of,
)
from app.models import get_llm
from app.retrieval import rrf_fuse, vector_retrieve


def require_inputs():
    required = [
        config.CORPUS_DIR / config.SESSION_DOC_NAME,
        config.NODES_FILE,
        config.BM25_FILE,
        config.VECTOR_DB_PATH,
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("缺少索引或工作副本，请先运行 scripts/01_build_index.py：")
        for path in missing:
            print(f"  - {path}")
        sys.exit(1)


def main():
    started = time.time()
    banner("步骤 3 / 3 · 更新验证：资料副本改为 20 分钟 -> 同步更新两路索引 -> 重新查询")

    require_inputs()
    target = config.CORPUS_DIR / config.SESSION_DOC_NAME
    text = target.read_text(encoding="utf-8")
    if config.OLD_SESSION_PHRASE not in text:
        if config.NEW_SESSION_PHRASE in text:
            print("工作副本已经是 20 分钟状态，请先运行 scripts/01_build_index.py 重置后再执行本脚本。")
        else:
            print(f"未在工作副本中找到待替换文本：{config.OLD_SESSION_PHRASE}")
        sys.exit(1)

    doc_id = f"doc:{config.SESSION_DOC_NAME}"
    nodes_before = ingest.load_nodes()
    old_doc_nodes = [n for n in nodes_before if n.ref_doc_id == doc_id]
    old_expiry = [n for n in old_doc_nodes if "30分钟" in n.get_content()]
    if len(old_expiry) != 1:
        raise RuntimeError(f"预期在 {config.SESSION_DOC_NAME} 中找到 1 个含“30分钟”的有效期分块，实际 {len(old_expiry)} 个")
    old_expiry_ids = [n.node_id for n in old_expiry]

    vector_store = indexes.open_vector_store()
    vector_index = indexes.load_vector_index(vector_store)
    bm25_before = indexes.BM25Index.from_persisted(nodes_before)
    row_before = indexes.vector_row_count(vector_store)

    section("更新前状态")
    vec_before = vector_retrieve(vector_index, config.QUERY, config.TOP_K)
    bm25_before_hits = bm25_before.retrieve(config.QUERY, config.TOP_K)
    info("变更文档", f"{config.CORPUS_DIR.relative_to(config.ROOT_DIR).as_posix()}/{config.SESSION_DOC_NAME}（doc_id={doc_id}）")
    info("旧有效期分块", f"{old_expiry[0].node_id} | {chapter_of(old_expiry[0])}")
    info("旧分块内容", snippet_of(old_expiry[0], 60))
    info("更新前向量 Top1", f"{vec_before[0].node.node_id} | {chapter_of(vec_before[0].node)}")
    info("更新前 BM25 Top1", f"{bm25_before_hits[0].node.node_id} | {chapter_of(bm25_before_hits[0].node)}")

    section("1. 修改作业资料副本（原始 login_demo_docs 不动）")
    updated_text = text.replace(config.OLD_SESSION_PHRASE, config.NEW_SESSION_PHRASE, 1)
    target.write_text(updated_text, encoding="utf-8", newline="\n")
    note(f"修改文件: {config.CORPUS_DIR.relative_to(config.ROOT_DIR).as_posix()}/{config.SESSION_DOC_NAME}")
    note(f"内容变更: {config.OLD_SESSION_PHRASE}  ->  {config.NEW_SESSION_PHRASE}")
    note("说明: 06 文档中的“临时锁定时长 30 分钟”属于账号锁定场景，保持原样")

    section("2. 重新分块并同步更新两路索引")
    documents = ingest.read_documents()
    nodes_after = ingest.chunk_documents(documents)
    new_doc_nodes = [n for n in nodes_after if n.ref_doc_id == doc_id]
    new_expiry = [n for n in new_doc_nodes if "20分钟" in n.get_content()]
    if len(new_expiry) != 1:
        raise RuntimeError(f"更新后预期找到 1 个含“20分钟”的有效期分块，实际 {len(new_expiry)} 个")
    new_expiry_ids = [n.node_id for n in new_expiry]
    ingest.save_nodes(nodes_after)

    inserted = indexes.update_document_vectors(vector_store, doc_id, new_doc_nodes)
    row_after = indexes.vector_row_count(vector_store)
    info(
        "向量索引",
        f"按 doc_id 删除旧分块 {len(old_doc_nodes)} 个，写入新分块 {inserted} 个；"
        f"Milvus 行数 {row_before} -> {row_after}",
    )

    bm25_after = indexes.BM25Index.build(nodes_after)
    bm25_after.save()
    bm25_payload = json.loads(config.BM25_FILE.read_text(encoding="utf-8"))
    info(
        "BM25 索引",
        f"基于更新后的 {len(nodes_after)} 个分块重建并覆盖保存（词表大小 {bm25_payload.get('vocab_size', 0)}）",
    )
    info("新旧有效期分块", f"{old_expiry_ids[0]}  ->  {new_expiry_ids[0]}")

    section("3. 旧分块退出校验")
    stale_vec = indexes.existing_ids(vector_store, old_expiry_ids)
    new_vec_present = indexes.existing_ids(vector_store, new_expiry_ids)
    bm25_ids = {d["node_id"] for d in bm25_payload["docs"]}
    stale_bm25 = [i for i in old_expiry_ids if i in bm25_ids]
    new_bm25_present = [i for i in new_expiry_ids if i in bm25_ids]

    checks = [
        ("向量索引已删除旧有效期分块", not stale_vec),
        ("向量索引已写入新有效期分块", bool(new_vec_present)),
        ("BM25 索引已移除旧有效期分块", not stale_bm25),
        ("BM25 索引已包含新有效期分块", bool(new_bm25_present)),
        ("向量索引总行数保持不变", row_after == len(nodes_after)),
    ]
    for label, ok in checks:
        check_line(ok, label)

    section("4. 重新查询同一个问题")
    info("查询问题", config.QUERY)
    vector_candidates = vector_retrieve(vector_index, config.QUERY, config.CANDIDATE_K)
    bm25_candidates = bm25_after.retrieve(config.QUERY, config.CANDIDATE_K)
    fused = rrf_fuse(
        vector_candidates,
        bm25_candidates,
        top_k=config.TOP_K,
        rrf_k=config.RRF_K,
    )

    print_channel_results(
        "① 向量检索（更新后）",
        vector_candidates,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
        mode="vector",
    )
    print_channel_results(
        "② BM25 关键词检索（更新后）",
        bm25_candidates,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
        mode="bm25",
    )
    print_fused_results(
        "③ RRF 混合检索（更新后）",
        fused,
        config.TOP_K,
        config.HIGHLIGHT_TOP_N,
    )

    llm = get_llm()
    answer, citations = rag.generate_answer(llm, config.QUERY, fused)
    print_answer_section(answer, citations, fused, config.DEEPSEEK_MODEL)

    top_ids = (
        {r.node.node_id for r in vector_candidates[: config.TOP_K]}
        | {r.node.node_id for r in bm25_candidates[: config.TOP_K]}
        | {r.node.node_id for r in fused}
    )
    cited_items = [fused[n - 1] for n in citations["valid"]]
    checks.extend(
        [
            ("三路 Top5 均不再返回旧有效期分块", not (top_ids & set(old_expiry_ids))),
            ("向量检索 Top5 包含新有效期分块", bool({r.node.node_id for r in vector_candidates[: config.TOP_K]} & set(new_expiry_ids))),
            ("BM25 检索 Top5 包含新有效期分块", bool({r.node.node_id for r in bm25_candidates[: config.TOP_K]} & set(new_expiry_ids))),
            ("RRF 结果包含新有效期分块", bool({r.node.node_id for r in fused} & set(new_expiry_ids))),
            ("回答包含新有效期“20分钟”", bool(re.search(r"20\s*分钟", answer))),
            ("回答不再声称会话有效期为 30 分钟", not re.search(r"30\s*分钟", answer)),
            ("回答包含合法引用编号", bool(citations["valid"]) and not citations["invalid"]),
            ("引用来源指向新的 20 分钟分块", any(item.node.node_id in new_expiry_ids for item in cited_items)),
        ]
    )

    section("5. 更新验证结果汇总")
    for label, ok in checks:
        check_line(ok, label)

    failed = [label for label, ok in checks if not ok]
    if failed:
        banner(f"更新验证未通过：{len(failed)} 项失败（总耗时 {time.time() - started:.1f}s）")
        sys.exit(1)
    banner(f"更新验证全部通过：两路索引均切换到 20 分钟，旧分块已退出检索（总耗时 {time.time() - started:.1f}s）")


if __name__ == "__main__":
    main()
