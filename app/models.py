import logging
import os
from functools import lru_cache

from app import config

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_QUIET_LOGGERS = (
    "transformers",
    "sentence_transformers",
    "huggingface_hub",
    "huggingface_hub.utils._http",
    "llama_index",
    "httpx",
)


def _silence_logs():
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


_silence_logs()


@lru_cache(maxsize=1)
def get_embed_model():
    import transformers
    from huggingface_hub import try_to_load_from_cache
    from llama_index.core.utils import get_cache_dir
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    _silence_logs()

    kwargs = {}
    cached_config = try_to_load_from_cache(
        config.EMBED_MODEL_NAME, "config.json", cache_dir=get_cache_dir()
    )
    if isinstance(cached_config, str):
        # 模型已缓存时跳过联网校验，避免网络不稳定导致加载卡住
        kwargs["local_files_only"] = True

    return HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL_NAME,
        embed_batch_size=16,
        show_progress_bar=False,
        **kwargs,
    )


def get_llm():
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在项目根目录的 .env 中配置")

    from llama_index.llms.deepseek import DeepSeek

    return DeepSeek(
        model=config.DEEPSEEK_MODEL,
        api_key=config.DEEPSEEK_API_KEY,
        api_base=config.DEEPSEEK_API_BASE,
        temperature=0,
        max_tokens=800,
    )
