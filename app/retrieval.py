from dataclasses import dataclass
from typing import Optional

from llama_index.core.schema import BaseNode, NodeWithScore


@dataclass
class FusedResult:
    node: BaseNode
    rrf_score: float
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None


def vector_retrieve(index, query: str, top_k: int) -> list[NodeWithScore]:
    return index.as_retriever(similarity_top_k=top_k).retrieve(query)


def rrf_fuse(
    vector_results: list[NodeWithScore],
    bm25_results: list[NodeWithScore],
    top_k: int,
    rrf_k: int = 60,
) -> list[FusedResult]:
    merged: dict[str, FusedResult] = {}

    for rank, item in enumerate(vector_results, start=1):
        entry = merged.setdefault(
            item.node.node_id, FusedResult(node=item.node, rrf_score=0.0)
        )
        entry.vector_rank = rank
        entry.vector_score = item.score

    for rank, item in enumerate(bm25_results, start=1):
        entry = merged.setdefault(
            item.node.node_id, FusedResult(node=item.node, rrf_score=0.0)
        )
        entry.bm25_rank = rank
        entry.bm25_score = item.score

    for entry in merged.values():
        score = 0.0
        if entry.vector_rank is not None:
            score += 1.0 / (rrf_k + entry.vector_rank)
        if entry.bm25_rank is not None:
            score += 1.0 / (rrf_k + entry.bm25_rank)
        entry.rrf_score = score

    ranked = sorted(
        merged.values(),
        key=lambda e: (
            -e.rrf_score,
            min(e.vector_rank or 10**6, e.bm25_rank or 10**6),
            e.node.node_id,
        ),
    )
    return ranked[:top_k]
