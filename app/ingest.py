import hashlib
import json
import shutil

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from app import config


def reset_corpus():
    if config.CORPUS_DIR.exists():
        shutil.rmtree(config.CORPUS_DIR)
    shutil.copytree(config.DOCS_DIR, config.CORPUS_DIR)


def read_documents() -> list[Document]:
    docs = []
    for path in sorted(config.CORPUS_DIR.glob("*.md")):
        docs.append(
            Document(
                id_=f"doc:{path.name}",
                text=path.read_text(encoding="utf-8"),
                metadata={"source": path.name},
            )
        )
    return docs


def chunk_documents(documents: list[Document]) -> list[TextNode]:
    parser = MarkdownNodeParser()
    splitter = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    nodes = splitter(parser.get_nodes_from_documents(documents))

    for node in nodes:
        source = node.metadata.get("source", "")
        header_path = node.metadata.get("header_path", "/") or "/"
        content = node.get_content()
        key = f"{source}|{header_path}|{content}"
        node.id_ = "chunk_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        node.metadata = {"source": source, "header_path": header_path}
    return nodes


def _source_relationship(node) -> RelatedNodeInfo | None:
    rel = node.relationships.get(NodeRelationship.SOURCE)
    if rel is None:
        return None
    return RelatedNodeInfo(node_id=rel.node_id)


def save_nodes(nodes: list[TextNode]):
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    payload = []
    for node in nodes:
        source = _source_relationship(node)
        payload.append(
            {
                "id": node.node_id,
                "doc_id": source.node_id if source else None,
                "text": node.get_content(),
                "metadata": node.metadata,
            }
        )
    config.NODES_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_nodes() -> list[TextNode]:
    if not config.NODES_FILE.exists():
        raise RuntimeError("未找到分块节点文件，请先运行 scripts/01_build_index.py")
    rows = json.loads(config.NODES_FILE.read_text(encoding="utf-8"))
    nodes = []
    for row in rows:
        node = TextNode(
            id_=row["id"],
            text=row["text"],
            metadata=row.get("metadata", {}),
        )
        if row.get("doc_id"):
            node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=row["doc_id"]
            )
        nodes.append(node)
    return nodes
