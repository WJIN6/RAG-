# RAG 智能文档问答系统

## 项目简介

本项目是一个基于 **Python + Streamlit + SentenceTransformer + Chroma + DeepSeek API** 的 RAG 智能文档问答系统。系统支持上传 TXT、PDF、DOCX 文档，对文档进行解析、清洗、分块切分、Embedding 向量化和 Chroma 向量索引构建。用户提问后，系统会先通过 Top-K 语义相似度检索召回相关文档片段，再将片段与问题拼接成 Prompt，调用 DeepSeek API 生成结构化回答，并展示引用来源。

项目适用于论文阅读、课程资料问答、企业知识库检索、项目文档问答等场景。

## 功能特性

- 支持 TXT / PDF / DOCX 文档上传与解析
- 支持文本清洗、Chunk 分块切分
- 支持 `chunk_size` 和 `chunk_overlap` 参数调节
- 使用 SentenceTransformer 生成文本 Embedding
- 使用 Chroma 构建本地向量数据库
- 支持 Top-K 语义相似度检索
- 支持相似度阈值过滤，减少低相关片段干扰
- 支持基于向量相似度和关键词重合度的轻量重排序
- 接入 DeepSeek API 生成正式 RAG 回答
- 支持答案引用来源展示
- 使用 SQLite 持久化保存问答历史

## 技术栈

| 模块 | 技术 |
|---|---|
| 开发语言 | Python |
| 可视化界面 | Streamlit |
| 文档解析 | PyMuPDF、python-docx |
| 文本向量化 | SentenceTransformer |
| 向量数据库 | Chroma |
| 大模型接口 | DeepSeek API |
| 历史记录 | SQLite |
| 环境变量 | python-dotenv |

## 系统流程

```text
上传文档
→ 文档解析 TXT / PDF / DOCX
→ 文本清洗
→ Chunk 分块切分
→ SentenceTransformer 向量化
→ Chroma 向量数据库存储
→ 用户输入问题
→ 问题向量化
→ Top-K 相似度检索
→ 相似度阈值过滤
→ 轻量重排序
→ 构建 RAG Prompt
→ 调用 DeepSeek API
→ 生成回答并展示引用来源
→ SQLite 保存问答历史
```

## 项目结构

```text
rag-doc-qa/
├── app.py                 # Streamlit 主程序
├── .env                   # DeepSeek API Key 配置文件
├── .gitignore             # Git 忽略文件
├── requirements.txt       # 项目依赖
├── chroma_db/             # Chroma 本地向量数据库
├── history.db             # SQLite 问答历史数据库
└── README.md              # 项目说明文档
```

## 环境准备

建议使用 Python 3.10 或 Python 3.11。

创建虚拟环境：

```bash
python -m venv .venv
```

Windows PowerShell 激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

如果提示禁止运行脚本，可以执行：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 安装依赖

```bash
pip install streamlit python-dotenv openai chromadb sentence-transformers pymupdf python-docx
```

如果网络较慢，可以使用清华镜像：

```bash
pip install streamlit python-dotenv openai chromadb sentence-transformers pymupdf python-docx -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 300 --retries 20
```

推荐的 `requirements.txt`：

```text
streamlit
python-dotenv
openai
chromadb
sentence-transformers
pymupdf
python-docx
```

## 配置 DeepSeek API

在项目根目录新建 `.env` 文件：

```env
DEEPSEEK_API_KEY=你的DeepSeek_API_Key
DEEPSEEK_MODEL=deepseek-chat
```

注意：不要将 `.env` 上传到 GitHub。

建议 `.gitignore` 写入：

```gitignore
.env
.venv/
chroma_db/
history.db
__pycache__/
```

## HuggingFace 镜像配置

首次加载 SentenceTransformer 模型可能需要下载模型。国内网络可设置镜像：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
```

也可以设置为长期环境变量：

```powershell
[Environment]::SetEnvironmentVariable("HF_ENDPOINT", "https://hf-mirror.com", "User")
[Environment]::SetEnvironmentVariable("HF_HUB_DISABLE_SYMLINKS_WARNING", "1", "User")
```

本项目默认使用模型：

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

## 运行项目

```bash
python -m streamlit run app.py
```

浏览器打开：

```text
http://localhost:8501
```

## 使用方法

1. 打开 Streamlit 页面。
2. 上传 TXT、PDF 或 DOCX 文档。
3. 设置检索参数：
   - `Top-K`：召回相关片段数量
   - `similarity_threshold`：相似度阈值
   - `chunk_size`：文本分块长度
   - `chunk_overlap`：分块重叠长度
   - `temperature`：大模型回答随机性
4. 点击“建立 Chroma 向量索引”。
5. 输入问题并点击“开始 RAG 问答”。
6. 查看 AI 回答、引用来源和问答历史。

## 参数说明

### Top-K

表示从向量数据库中召回最相关的前 K 个片段。一般建议设置为 3 到 5。

### chunk_size

表示每个文本片段的最大长度。太小会导致语义不完整，太大可能包含过多无关内容。

### chunk_overlap

表示相邻片段之间的重叠长度，用于避免重要语义被切分边界截断。

### similarity_threshold

表示相似度阈值。低于阈值的片段会被过滤，避免无关片段进入大模型回答。

### temperature

控制大模型回答随机性。文档问答场景建议设置为 0.1 到 0.3。

## 核心模块说明

### 文档解析

- TXT：按 UTF-8 或 GBK 解码
- PDF：使用 PyMuPDF 提取每页文本
- DOCX：使用 python-docx 提取段落文本

### 文本切分

系统按照 `chunk_size` 和 `chunk_overlap` 将长文档切分为多个 Chunk，并保存 `filename`、`chunk_id`、`start`、`end`、`length` 和 `content`。

### 向量检索

系统使用 SentenceTransformer 将 Chunk 和用户问题转换为 Embedding 向量，并使用 Chroma 进行 Top-K 语义相似度检索。

### 相似度阈值过滤

Chroma 会返回相对最相似的片段，但不一定真正相关。系统加入 `similarity_threshold`，过滤低相关片段，减少大模型幻觉。

### 轻量重排序

系统在向量召回后进行轻量 rerank：

```text
final_score = similarity * 0.8 + keyword_score * 0.2
```

其中 `similarity` 是向量相似度，`keyword_score` 是问题关键词与片段的重合度。

### RAG Prompt

系统将检索片段和用户问题拼接成 Prompt，并要求模型：

- 只根据文档片段回答
- 不编造文档中不存在的信息
- 信息不足时回答“根据当前文档无法确定”
- 按“问题理解、文档依据、总结回答、引用来源”格式输出

### SQLite 历史记录

系统将问答记录保存到 `history.db`，包括问题、回答、检索参数、引用来源和时间。

## 项目亮点

1. 实现了完整 RAG 链路：文档解析、文本切分、向量化、向量检索、Prompt 拼接和大模型回答。
2. 使用 Chroma 实现本地持久化向量索引。
3. 使用 SentenceTransformer 实现中英文语义向量检索。
4. 接入 DeepSeek API 生成中文结构化回答。
5. 通过相似度阈值和 Prompt 约束降低幻觉。
6. 通过引用来源展示提高可追溯性和可解释性。
7. 使用 SQLite 保存问答历史，提升工程完整性。

## 当前不足与后续优化

- 当前 PDF 解析主要适合文字版 PDF，扫描版 PDF 后续可接入 OCR。
- 当前 rerank 是轻量规则重排序，后续可接入专业 Reranker 模型。
- 当前为本地单机应用，后续可改造成 FastAPI + Vue 前后端分离架构。
- 当前使用 SQLite，后续可替换为 MySQL 或 PostgreSQL。
- 后续可支持多知识库管理、用户登录、权限控制和 Docker 部署。

## 面试介绍话术

本项目是一个基于 RAG 检索增强生成的智能文档问答系统，主要用于论文资料、课程文档和企业知识库问答场景。系统支持 TXT、PDF、DOCX 文档上传，能够对文档进行解析、清洗和 Chunk 切分，然后使用 SentenceTransformer 将文档片段转换为 Embedding 向量，并存入 Chroma 向量数据库。用户提问后，系统会通过 Top-K 语义检索召回相关片段，再经过相似度阈值过滤和轻量重排序，最后将片段和问题拼接成 RAG Prompt，调用 DeepSeek API 生成结构化回答。系统同时展示引用来源，并使用 SQLite 保存问答历史，从而提升回答的准确性、可追溯性和工程完整性。

## 常见问题

### 上传 PDF 后没有文本怎么办？

可能是扫描版 PDF。当前系统主要支持文字版 PDF，扫描版 PDF 需要后续接入 OCR。

### 为什么相似度很低？

可能是问题与文档内容不相关，或者分块参数不合适。可以调整 `chunk_size`、`chunk_overlap` 或降低相似度阈值。

### 为什么问文档没有的内容，系统回答无法确定？

这是正常现象。RAG 系统要求模型基于文档回答，如果文档中没有相关内容，就应该回答无法确定，而不是凭空编造。

## 许可证

本项目仅用于学习、课程实践和求职项目展示。
