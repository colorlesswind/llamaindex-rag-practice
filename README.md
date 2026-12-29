# LlamaIndex RAG 实践：向量检索 + BM25 + RRF 混合检索

基于 LlamaIndex 构建的本地 RAG Demo：读取 `login_demo_docs/` 中的中文登录系统文档，使用**同一批分块节点**建立向量索引（Milvus Lite + BGE）和 BM25 关键词索引，对比三种检索方式（向量 / BM25 / RRF 混合），并把混合检索证据交给 DeepSeek 生成带来源引用的回答，最后验证资料更新后两路索引同步生效。

## 技术栈

| 组件 | 选型 |
|---|---|
| RAG 框架 | LlamaIndex（`llama-index-core` 0.14.x） |
| 生成模型（LLM） | DeepSeek `deepseek-flash`（OpenAI 兼容接口） |
| Embedding | `BAAI/bge-small-zh-v1.5`（本地 HuggingFaceEmbedding，512 维） |
| 向量数据库 | Milvus Lite（本地 `.db` 文件，无需启动服务） |
| 关键词检索 | jieba 中文分词 + BM25（`bm25s`，k1=1.5, b=0.75） |
| 混合检索 | 自实现 RRF 融合（k=60，两路各取候选 Top10 → 融合 Top5） |

> DeepSeek 开放平台不提供 Embedding 接口，因此 Embedding 使用独立的本地 BGE 中文模型，生成回答使用 DeepSeek。

## 目录结构

```
app/
  config.py       # 路径、模型、检索参数配置（读取 .env）
  models.py       # BGE Embedding 与 DeepSeek LLM 初始化
  ingest.py       # 读取文档、Markdown 分块、稳定节点 ID、节点持久化
  indexes.py      # Milvus 向量索引与 BM25 索引的构建 / 加载 / 更新
  retrieval.py    # 向量检索、BM25 检索、RRF 融合
  rag.py          # 提示词构造、DeepSeek 生成回答、引用解析
  display.py      # 终端输出排版（前 3 条 ★ 高亮，支持 ANSI 颜色）
scripts/
  01_build_index.py     # 步骤 1：建库
  02_query_compare.py   # 步骤 2：三路查询对比 + 带引用回答
  03_update_verify.py   # 步骤 3：更新资料副本为 20 分钟并验证
data/                   # 运行生成（已 gitignore）：
  corpus/               #   工作副本（从 login_demo_docs 复制，更新只改这里）
  milvus_lite.db/       #   Milvus Lite 向量索引
  storage/nodes.json    #   分块节点清单（向量/BM25 共用）
  storage/bm25_index.json # BM25 索引（jieba 分词后的语料）
login_demo_docs/        # 原始资料（只读，脚本不会修改）
.env                    # 本地密钥配置（已 gitignore）
.env.example            # 配置模板
```

## 环境准备

已使用 conda 环境 `llamaindex-rag-practice`（Python 3.12）：

```bash
conda activate llamaindex-rag-practice
pip install -r requirements.txt
```

配置密钥：复制 `.env.example` 为 `.env`，填入 `DEEPSEEK_API_KEY`。

首次运行会自动从 HuggingFace 下载 `BAAI/bge-small-zh-v1.5`（约 100MB）；如网络受限可先设置 `HF_ENDPOINT=https://hf-mirror.com`。

## 运行（按顺序执行）

在项目根目录运行：

```bash
# 步骤 1：读取资料、分块、建向量索引 + BM25 索引（截图 1：建库结果）
python scripts/01_build_index.py

# 步骤 2：三路查询 Top5 对比 + DeepSeek 带引用回答（截图 2：三路查询对比与回答）
python scripts/02_query_compare.py

# 步骤 3：副本改 20 分钟 -> 更新两路索引 -> 重查验证（截图 3：更新后的回答）
python scripts/03_update_verify.py
```

说明：

- 查询问题固定为 **“登录会话的有效期是多少分钟？”**。
- 每次展示 **Top 5**，其中**前 3 条用 `★` 标记**；在 Windows Terminal / VS Code 等支持 ANSI 的交互终端中同时以黄色加粗高亮，重定向输出时自动关闭颜色。
- 步骤 3 只修改工作副本 `data/corpus/03-登录会话管理.md`，原始 `login_demo_docs/` 保持不变；若想重新演示，先重跑 `01_build_index.py`（会重置副本与索引），再依次运行 02、03。
- 步骤 3 带有 13 项自动校验（旧分块在向量库和 BM25 中均已删除、三路 Top5 不再返回旧分块、回答为新值 20 分钟、引用指向新分块等），全部通过才以退出码 0 结束。
- 本次运行的验收证据已按题目分类保存在 `evidence/` 目录（见 `evidence/README.md`）。

## 可配置项（.env）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | - | DeepSeek API Key（必填） |
| `DEEPSEEK_MODEL` | `deepseek-flash` | 生成模型 |
| `DEEPSEEK_API_BASE` | `https://api.deepseek.com` | API 地址 |
| `TOP_K` | `5` | 各检索方式展示条数 |
| `HIGHLIGHT_TOP_N` | `3` | 高亮的前 N 条 |
| `CANDIDATE_K` | `10` | RRF 融合时每路候选池大小 |
| `RRF_K` | `60` | RRF 平滑常数 |
| `EMBED_MODEL_NAME` | `BAAI/bge-small-zh-v1.5` | Embedding 模型 |
| `EMBED_DIM` | `512` | 向量维度（需与模型一致） |

## 实现要点

1. **分块**：10 篇文档经 `MarkdownNodeParser` 按标题层级切分，再由 `SentenceSplitter(chunk_size=300, overlap=40)` 兜底，共 52 个节点；每个节点带 `source`（来源文件）与 `header_path` 元数据，节点 ID 由「来源 + 标题路径 + 内容」哈希生成，内容不变则 ID 稳定。
2. **向量索引**：BGE 生成 512 维向量写入 Milvus Lite（`data/milvus_lite.db`，collection `login_docs`），可跨进程加载。
3. **BM25 索引**：LlamaIndex 内置 BM25Retriever 无法直接接入自定义中文分词，因此基于同一批节点使用 jieba 分词 + `bm25s` 构建中文 BM25，并持久化分词后的语料（`data/storage/bm25_index.json`）。查询和文档使用同一分词器（含停用词过滤）。
4. **RRF 混合**：公式 `RRF(d) = Σ 1 / (k + rank(d))`，k=60；两路各取 Top10 按节点 ID 去重融合后取 Top5，同时输出两路原始排名与分数。
5. **生成与引用**：RRF Top5 证据编号 `[1]`~`[5]` 注入提示词，要求 DeepSeek 仅依据资料回答并标注引用编号；程序解析引用编号并映射回「来源文件 + 所属章节 + 节点 ID」，对越界引用做校验。
6. **增量更新**：步骤 3 记录旧有效期分块 ID，按 `doc_id` 删除 `03-登录会话管理.md` 的全部旧向量并写入重新分块后的节点（其余 9 篇不动），BM25 用最新节点集重建并覆盖保存；随后校验旧分块彻底退出两路索引与检索结果。

## 验收证据与阅读指引

本次运行（2026-12-29，conda 环境 `llamaindex-rag-practice`，Python 3.12）的验收证据已按题目分类保存在 [`evidence/`](evidence/README.md)。

### 证据索引

| 题目 | 验收要点说明 | 原始控制台输出 | 其他证据 |
|---|---|---|---|
| 1. 建立索引 | [README](evidence/01-建立索引/README.md) | [output.txt](evidence/01-建立索引/output.txt) | - |
| 2. 查询对比与回答 | [README](evidence/02-查询对比与回答/README.md) | [output.txt](evidence/02-查询对比与回答/output.txt) | - |
| 3. 更新验证 | [README](evidence/03-更新验证/README.md) | [output.txt](evidence/03-更新验证/output.txt) | [diff.txt](evidence/03-更新验证/diff.txt)、[updated_03-登录会话管理.md](evidence/03-更新验证/updated_03-登录会话管理.md) |

关键结论：

- 题目 1：10 篇文档 -> 52 个分块节点；同一批节点建立 Milvus Lite 向量索引 52 条和 BM25 索引 52 条（词表 587），索引已持久化。
- 题目 2：向量、BM25、RRF 三路均输出 Top5（前 3 条 `★` 高亮），Top1 均命中“会话有效期”；DeepSeek 回答“登录会话的有效期是 30 分钟 [1]”。
- 题目 3：资料副本改为 20 分钟并同步更新两路索引，旧分块 `chunk_070761d28cc75981` 退出检索，新分块 `chunk_20687e0175091666` 生效；重新回答“20 分钟 [1]”，13 项校验全部 PASS。

### 建议阅读顺序

1. **[evidence/README.md](evidence/README.md)**：先看总览表，了解三题证据目录与结论摘要。
2. **题目 1**：读 [evidence/01-建立索引/README.md](evidence/01-建立索引/README.md) 的验收对照表，再打开 [output.txt](evidence/01-建立索引/output.txt) 核对建库结果（节点数量、两路索引条数、索引文件、分块样例）。
3. **题目 2**：读 [evidence/02-查询对比与回答/README.md](evidence/02-查询对比与回答/README.md)，再在 [output.txt](evidence/02-查询对比与回答/output.txt) 中依次查看 ① 向量、② BM25、③ RRF 三路 Top5 及末尾的 DeepSeek 回答、引用来源和 6 项校验。
4. **题目 3**：先看 [diff.txt](evidence/03-更新验证/diff.txt)（仅有效期 30 -> 20 一行差异）和 [updated_03-登录会话管理.md](evidence/03-更新验证/updated_03-登录会话管理.md)，再读 [evidence/03-更新验证/README.md](evidence/03-更新验证/README.md)，最后在 [output.txt](evidence/03-更新验证/output.txt) 中重点看“2. 重新分块并同步更新两路索引”“3. 旧分块退出校验”“4. 重新查询同一个问题”“5. 更新验证结果汇总”。

> 说明：`output.txt` 为脚本真实运行的完整输出（UTF-8 纯文本，重定向时不带 ANSI 颜色码，前 3 条用 `★` 标记）；如需彩色高亮截图，可在终端中按 `01 -> 02 -> 03` 重新运行脚本。当前 `data/` 为题目 3 执行后的 20 分钟状态，重跑 `01_build_index.py` 会重置为 30 分钟初始状态。

