import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config, indexes, ingest
from app.display import banner, chapter_of, info, note, section


def file_size_kb(path: Path) -> str:
    if path.is_dir():
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    else:
        total = path.stat().st_size
    return f"{total / 1024:.1f} KB"


def rel(path: Path) -> str:
    return path.relative_to(config.ROOT_DIR).as_posix()


def main():
    started = time.time()
    banner("步骤 1 / 3 · 建立索引：同一批分块节点 -> 向量索引 + BM25 关键词索引")

    section("配置")
    info("原始资料", f"{config.DOCS_DIR.name}/ ({len(list(config.DOCS_DIR.glob('*.md')))} 篇 Markdown)")
    info("工作副本", f"{rel(config.CORPUS_DIR)}/（不修改原始资料）")
    info("分块策略", f"MarkdownNodeParser + SentenceSplitter(chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    info("Embedding", f"{config.EMBED_MODEL_NAME}（本地 HuggingFaceEmbedding，dim={config.EMBED_DIM}）")
    info("向量库", f"Milvus Lite -> {rel(config.VECTOR_DB_PATH)}（collection={config.COLLECTION_NAME}）")
    info("关键词索引", f"jieba 中文分词 + BM25(k1={indexes.BM25_K1}, b={indexes.BM25_B})")

    section("1. 读取资料并分块")
    ingest.reset_corpus()
    documents = ingest.read_documents()
    nodes = ingest.chunk_documents(documents)
    ingest.save_nodes(nodes)
    note(f"读取文档: {len(documents)} 篇")
    note(f"生成分块节点: {len(nodes)} 个（向量索引与 BM25 共用同一批节点）")

    section("2. 建立并保存两路索引")
    t0 = time.time()
    vector_store, _ = indexes.build_vector_index(nodes)
    vector_seconds = time.time() - t0
    bm25 = indexes.BM25Index.build(nodes)
    bm25.save()

    row_count = indexes.vector_row_count(vector_store)
    bm25_payload = __import__("json").loads(config.BM25_FILE.read_text(encoding="utf-8"))
    bm25_vocab = bm25_payload.get("vocab_size", 0)
    note(f"向量嵌入 + 写入 Milvus Lite 完成，耗时 {vector_seconds:.1f}s")
    note(f"BM25 索引构建并持久化完成，耗时 {time.time() - t0 - vector_seconds:.1f}s")

    section("3. 建库结果")
    info("文档数量", len(documents))
    info("分块节点总数", len(nodes))
    info("向量索引条数", f"{row_count}（Milvus Lite collection: {config.COLLECTION_NAME}）")
    info("BM25 语料条数", f"{len(bm25.nodes)}（词表大小 {bm25_vocab}）")
    info("向量索引位置", f"{rel(config.VECTOR_DB_PATH)}/（Milvus Lite 本地库，{file_size_kb(config.VECTOR_DB_PATH)}）")
    info("节点清单文件", f"{rel(config.NODES_FILE)} ({file_size_kb(config.NODES_FILE)})")
    info("BM25 索引文件", f"{rel(config.BM25_FILE)} ({file_size_kb(config.BM25_FILE)})")

    per_file = Counter(n.metadata.get("source", "?") for n in nodes)
    print("  各文档分块数量：")
    for source in sorted(per_file):
        print(f"    - {source}: {per_file[source]} 块")

    section("4. 带来源的分块样例")
    sample = next(
        (n for n in nodes if config.OLD_SESSION_PHRASE in n.get_content()),
        nodes[0],
    )
    info("节点 ID", sample.node_id)
    info("来源文件", f"{rel(config.CORPUS_DIR)}/{sample.metadata.get('source')}")
    info("所属章节", chapter_of(sample))
    info("字符数", len(sample.get_content()))
    print("  分块内容：")
    for line in sample.get_content().splitlines():
        print(f"    {line}")

    banner(f"建库完成：{len(documents)} 篇文档 -> {len(nodes)} 个节点，向量索引与 BM25 索引均已保存（总耗时 {time.time() - started:.1f}s）")
    note("下一步：运行 scripts/02_query_compare.py 进行三路检索对比")


if __name__ == "__main__":
    main()
