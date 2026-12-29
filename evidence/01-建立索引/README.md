# 题目 1：建立索引（向量 + BM25）

**作业要求**：使用 Python 和 LlamaIndex 读取登录资料并分块，基于同一批节点建立向量索引和 BM25 关键词索引；使用真实 Embedding，保存索引，输出节点数量及一条带来源的分块样例。

**执行命令**：

```bash
conda activate llamaindex-rag-practice
python scripts/01_build_index.py
```

**原始证据**：[output.txt](output.txt)

## 验收要点对照

| 要求 | 证据（见 output.txt） |
|---|---|
| 读取登录资料并分块 | 10 篇 Markdown -> 52 个分块节点（`MarkdownNodeParser` + `SentenceSplitter(chunk_size=300, overlap=40)`），并列出各文档分块数 |
| 同一批节点建立两路索引 | 向量索引 52 条（collection `login_docs`）、BM25 语料 52 条（jieba 分词 + bm25s，词表 587），均来自这 52 个节点 |
| 使用真实 Embedding | `BAAI/bge-small-zh-v1.5` 本地 HuggingFaceEmbedding，512 维（非 Mock） |
| 保存索引 | `data/milvus_lite.db/`（Milvus Lite，约 194.6 KB）、`data/storage/nodes.json`（23.0 KB）、`data/storage/bm25_index.json`（18.4 KB） |
| 输出节点数量 | 文档数量 10，分块节点总数 52，向量索引条数 52，BM25 语料条数 52 |
| 一条带来源的分块样例 | 节点 ID `chunk_070761d28cc75981`，来源 `data/corpus/03-登录会话管理.md`，章节 `登录会话管理 > 会话有效期`，内容含“登录会话的有效期是30分钟” |
