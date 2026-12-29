import re

from llama_index.core.llms import ChatMessage, MessageRole

from app.display import chapter_of
from app.retrieval import FusedResult

SYSTEM_PROMPT = (
    "你是企业统一登录系统的知识库助手。只能依据用户提供的参考资料回答问题，"
    "不得使用参考资料之外的信息。回答要简洁准确，并在相关结论后用 [编号] 标注引用来源，"
    "例如 [1]。如果参考资料不足以回答，请明确说明“参考资料中未找到答案”。"
)


def build_context(results: list[FusedResult]) -> str:
    blocks = []
    for i, item in enumerate(results, start=1):
        source = item.node.metadata.get("source", "未知来源")
        blocks.append(
            f"[{i}] 来源：{source} · {chapter_of(item.node)}\n"
            f"内容：{item.node.get_content().strip()}"
        )
    return "\n\n".join(blocks)


def generate_answer(llm, query: str, results: list[FusedResult]):
    user_prompt = (
        f"参考资料：\n\n{build_context(results)}\n\n"
        f"问题：{query}\n\n"
        "请用中文回答，保留 [编号] 形式的引用标注。"
    )
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=user_prompt),
    ]
    response = llm.chat(messages)
    answer = response.message.content or ""
    citations = extract_citations(answer, len(results))
    return answer.strip(), citations


def extract_citations(answer: str, evidence_count: int) -> dict:
    numbers = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    valid = sorted({n for n in numbers if 1 <= n <= evidence_count})
    invalid = sorted({n for n in numbers if not (1 <= n <= evidence_count)})
    return {"valid": valid, "invalid": invalid}
