import json
import logging
import re
import shutil

import bm25s
import jieba
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import BaseNode, NodeWithScore
from llama_index.vector_stores.milvus import MilvusVectorStore

from app import config
from app.models import get_embed_model

jieba.setLogLevel(logging.WARNING)

BM25_K1 = 1.5
BM25_B = 0.75

_STOPWORDS = set(
    "的 了 是 在 和 与 及 或 为 等 吗 呢 啊 就 都 而 之 其 请 可以 需要 如何 "
    "什么 多少 怎么 哪些 一个 这个 那个 我们 你 我 他".split()
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if not token or token in _STOPWORDS:
            continue
        if not re.search(r"[\w\u4e00-\u9fff]", token):
            continue
        tokens.append(token)
    return tokens


def build_vector_index(nodes: list[BaseNode]) -> tuple[MilvusVectorStore, VectorStoreIndex]:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if config.VECTOR_DB_PATH.exists():
        shutil.rmtree(config.VECTOR_DB_PATH)
    vector_store = MilvusVectorStore(
        uri=str(config.VECTOR_DB_PATH),
        collection_name=config.COLLECTION_NAME,
        overwrite=True,
        dim=config.EMBED_DIM,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=get_embed_model(),
    )
    return vector_store, index


def open_vector_store() -> MilvusVectorStore:
    if not config.VECTOR_DB_PATH.exists():
        raise RuntimeError("未找到向量索引数据，请先运行 scripts/01_build_index.py")
    vector_store = MilvusVectorStore(
        uri=str(config.VECTOR_DB_PATH),
        collection_name=config.COLLECTION_NAME,
        overwrite=False,
        dim=config.EMBED_DIM,
    )
    if not vector_store.client.has_collection(config.COLLECTION_NAME):
        raise RuntimeError("Milvus collection 不存在，请先运行 scripts/01_build_index.py")
    vector_store.client.load_collection(config.COLLECTION_NAME)
    return vector_store


def load_vector_index(vector_store: MilvusVectorStore | None = None) -> VectorStoreIndex:
    store = vector_store or open_vector_store()
    return VectorStoreIndex.from_vector_store(store, embed_model=get_embed_model())


class BM25Index:
    def __init__(self, nodes: list[BaseNode], engine: bm25s.BM25):
        self.nodes = nodes
        self.engine = engine

    @classmethod
    def build(cls, nodes: list[BaseNode], token_docs: list[list[str]] | None = None):
        token_docs = token_docs or [tokenize(n.get_content()) for n in nodes]
        engine = bm25s.BM25(k1=BM25_K1, b=BM25_B)
        engine.index(token_docs, show_progress=False)
        return cls(nodes, engine)

    def save(self):
        config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        docs = []
        vocab = set()
        for node in self.nodes:
            tokens = tokenize(node.get_content())
            vocab.update(tokens)
            docs.append({"node_id": node.node_id, "tokens": tokens})
        payload = {
            "tokenizer": "jieba",
            "k1": BM25_K1,
            "b": BM25_B,
            "vocab_size": len(vocab),
            "docs": docs,
        }
        config.BM25_FILE.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def from_persisted(cls, nodes: list[BaseNode]):
        if not config.BM25_FILE.exists():
            raise RuntimeError("未找到 BM25 索引文件，请先运行 scripts/01_build_index.py")
        data = json.loads(config.BM25_FILE.read_text(encoding="utf-8"))
        node_by_id = {n.node_id: n for n in nodes}
        saved_docs = data.get("docs", [])
        if {d["node_id"] for d in saved_docs} != set(node_by_id):
            raise RuntimeError("BM25 索引与当前分块不一致，请重新运行 scripts/01_build_index.py")
        ordered_nodes = [node_by_id[d["node_id"]] for d in saved_docs]
        token_docs = [d["tokens"] for d in saved_docs]
        return cls.build(ordered_nodes, token_docs)

    def retrieve(self, query: str, top_k: int) -> list[NodeWithScore]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.nodes:
            return []
        k = min(top_k, len(self.nodes))
        indexes, scores = self.engine.retrieve(
            [query_tokens], k=k, show_progress=False
        )
        results = []
        for idx, score in zip(indexes[0], scores[0]):
            score = float(score)
            if score <= 0:
                continue
            results.append(
                NodeWithScore(node=self.nodes[int(idx)], score=score)
            )
        return results


def update_document_vectors(
    vector_store: MilvusVectorStore,
    doc_id: str,
    new_nodes: list[BaseNode],
) -> int:
    vector_store.delete(ref_doc_id=doc_id)
    embed_model = get_embed_model()
    for node in new_nodes:
        node.embedding = embed_model.get_text_embedding(node.get_content())
    if new_nodes:
        vector_store.add(new_nodes)
    return len(new_nodes)


def vector_row_count(vector_store: MilvusVectorStore) -> int:
    stats = vector_store.client.get_collection_stats(config.COLLECTION_NAME)
    return int(stats["row_count"])


def existing_ids(vector_store: MilvusVectorStore, ids: list[str]) -> list[str]:
    if not ids:
        return []
    rows = vector_store.client.get(
        collection_name=config.COLLECTION_NAME, ids=ids
    )
    return [row["id"] for row in rows]
