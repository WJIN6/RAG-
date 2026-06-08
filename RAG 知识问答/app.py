import os
import re
import json
import sqlite3
import hashlib
from datetime import datetime

import streamlit as st
import chromadb
import fitz  # PyMuPDF
import docx
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# =========================
# 1. 基础配置
# =========================

load_dotenv()

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CHROMA_DIR = "./chroma_db"
DB_PATH = "./history.db"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


st.set_page_config(
    page_title="RAG 智能文档问答系统",
    page_icon="📚",
    layout="wide"
)


# =========================
# 2. 缓存资源
# =========================

@st.cache_resource
def load_embedding_model():
    """
    加载 Embedding 模型。
    使用缓存避免每次交互都重新加载模型。
    """
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource
def get_chroma_client():
    """
    创建 Chroma 持久化客户端。
    """
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


@st.cache_resource
def get_deepseek_client():
    """
    创建 DeepSeek API 客户端。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        return None

    return OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )


# =========================
# 3. SQLite 问答历史
# =========================

def init_db():
    """
    初始化 SQLite 数据库。
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS qa_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            question TEXT,
            answer TEXT,
            top_k INTEGER,
            chunk_size INTEGER,
            chunk_overlap INTEGER,
            similarity_threshold REAL,
            sources_json TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_qa_history(
    filename,
    question,
    answer,
    top_k,
    chunk_size,
    chunk_overlap,
    similarity_threshold,
    sources
):
    """
    保存问答历史到 SQLite。
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO qa_history (
            filename,
            question,
            answer,
            top_k,
            chunk_size,
            chunk_overlap,
            similarity_threshold,
            sources_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        question,
        answer,
        top_k,
        chunk_size,
        chunk_overlap,
        similarity_threshold,
        json.dumps(sources, ensure_ascii=False),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def load_qa_history(limit=10):
    """
    读取最近的问答历史。
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            filename,
            question,
            answer,
            top_k,
            chunk_size,
            chunk_overlap,
            similarity_threshold,
            sources_json,
            created_at
        FROM qa_history
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    history = []
    for row in rows:
        history.append({
            "id": row[0],
            "filename": row[1],
            "question": row[2],
            "answer": row[3],
            "top_k": row[4],
            "chunk_size": row[5],
            "chunk_overlap": row[6],
            "similarity_threshold": row[7],
            "sources": json.loads(row[8]) if row[8] else [],
            "created_at": row[9]
        })

    return history


def clear_qa_history():
    """
    清空问答历史。
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM qa_history")
    conn.commit()
    conn.close()


# =========================
# 4. 文档解析
# =========================

def read_txt_file(uploaded_file):
    """
    读取 TXT 文件。
    """
    file_bytes = uploaded_file.getvalue()

    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("gbk", errors="ignore")


def read_pdf_file(uploaded_file):
    """
    读取 PDF 文件文本。
    使用 PyMuPDF 按页提取文本。
    """
    file_bytes = uploaded_file.getvalue()
    text_list = []

    with fitz.open(stream=file_bytes, filetype="pdf") as pdf_doc:
        for page_index, page in enumerate(pdf_doc, start=1):
            page_text = page.get_text("text")
            if page_text.strip():
                text_list.append(f"\n[第 {page_index} 页]\n{page_text}")

    return "\n".join(text_list)


def read_docx_file(uploaded_file):
    """
    读取 DOCX 文件文本。
    使用 python-docx 提取段落。
    """
    document = docx.Document(uploaded_file)
    paragraphs = []

    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    return "\n".join(paragraphs)


def read_uploaded_file(uploaded_file):
    """
    根据文件后缀选择解析方式。
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return read_txt_file(uploaded_file)
    elif filename.endswith(".pdf"):
        return read_pdf_file(uploaded_file)
    elif filename.endswith(".docx"):
        return read_docx_file(uploaded_file)
    else:
        raise ValueError("暂不支持该文件格式，请上传 TXT、PDF 或 DOCX 文件。")


def clean_text(text):
    """
    文本清洗。
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# =========================
# 5. 文本切分
# =========================

def split_text_into_chunks(text, chunk_size=500, chunk_overlap=100):
    """
    将长文本切分为 Chunk。
    """
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    chunks = []
    start = 0
    chunk_id = 1
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        content = text[start:end].strip()

        if content:
            chunks.append({
                "chunk_id": chunk_id,
                "start": start,
                "end": end,
                "content": content,
                "length": len(content)
            })
            chunk_id += 1

        if end == text_length:
            break

        start = end - chunk_overlap

    return chunks


# =========================
# 6. Chroma 向量索引
# =========================

def make_knowledge_base_key(file_text_pairs):
    """
    根据多个文件名和内容生成知识库唯一 key。
    file_text_pairs: [(filename, text), ...]
    """
    raw_parts = []

    for filename, text in file_text_pairs:
        raw_parts.append(filename)
        raw_parts.append(text[:3000])

    raw = "\n".join(raw_parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()

def make_collection_name(file_key):
    """
    生成 Chroma collection 名称。
    """
    return f"rag_{file_key[:12]}"


def build_chroma_index(chunks, collection_name):
    """
    建立多文档 Chroma 向量索引。

    chunks 中的每个 chunk 都需要包含：
    filename、chunk_id、start、end、length、content
    """
    if not chunks:
        raise ValueError("chunks 为空，无法建立向量索引")

    model = load_embedding_model()
    client = get_chroma_client()

    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    documents = [chunk["content"] for chunk in chunks]

    ids = [
        f"{collection_name}_{chunk['filename']}_chunk_{chunk['chunk_id']}_{i}"
        for i, chunk in enumerate(chunks)
    ]

    metadatas = [
        {
            "filename": chunk["filename"],
            "chunk_id": chunk["chunk_id"],
            "start": chunk["start"],
            "end": chunk["end"],
            "length": chunk["length"]
        }
        for chunk in chunks
    ]

    embeddings = model.encode(
        documents,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False
    ).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return {
        "collection_name": collection_name,
        "count": len(chunks),
        "filename": "多文档知识库"
    }


# =========================
# 7. 检索、阈值过滤、重排序
# =========================

def extract_terms(text):
    """
    简单关键词提取，用于轻量 rerank。
    """
    text = text.lower()
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)

    raw_terms = [t.strip() for t in text.split() if t.strip()]

    stop_words = {
        "的", "了", "是", "和", "与", "或", "在", "中", "请", "一下",
        "什么", "如何", "怎么", "有没有", "是否", "介绍", "说明"
    }

    terms = []
    for term in raw_terms:
        if term not in stop_words and len(term) >= 2:
            terms.append(term)

    # 额外提取英文/数字词，例如 RAG、Spring、Boot
    english_terms = re.findall(r"[A-Za-z0-9\-]+", text)
    for term in english_terms:
        term = term.lower()
        if term not in terms and len(term) >= 2:
            terms.append(term)

    return list(set(terms))


def keyword_overlap_score(question, content):
    """
    计算问题和片段的关键词重合度。
    """
    q_terms = extract_terms(question)
    if not q_terms:
        return 0.0

    content_lower = content.lower()
    hit = 0

    for term in q_terms:
        if term in content_lower:
            hit += 1

    return hit / len(q_terms)


def rerank_chunks(question, retrieved_chunks):
    """
    轻量重排序：
    final_score = similarity * 0.8 + keyword_score * 0.2
    """
    reranked = []

    for item in retrieved_chunks:
        keyword_score = keyword_overlap_score(question, item["content"])
        final_score = item["similarity"] * 0.8 + keyword_score * 0.2

        new_item = dict(item)
        new_item["keyword_score"] = keyword_score
        new_item["final_score"] = final_score

        reranked.append(new_item)

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    return reranked


def query_chroma(
    collection_name,
    question,
    top_k=3,
    similarity_threshold=0.35,
    fetch_multiplier=3
):
    """
    Chroma 检索 + 相似度阈值过滤 + rerank。

    先从 Chroma 多召回一些候选片段，再进行阈值过滤和轻量重排序。
    """
    model = load_embedding_model()
    client = get_chroma_client()
    collection = client.get_collection(name=collection_name)

    count = collection.count()
    if count == 0:
        return []

    fetch_k = min(max(top_k * fetch_multiplier, top_k), count)

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=fetch_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc_text, metadata, distance in zip(documents, metadatas, distances):
        similarity = 1 - distance

        if similarity >= similarity_threshold:
            retrieved_chunks.append({
                "content": doc_text,
                "metadata": metadata,
                "distance": distance,
                "similarity": similarity
            })

    if not retrieved_chunks:
        return []

    reranked = rerank_chunks(question, retrieved_chunks)
    return reranked[:top_k]


# =========================
# 8. Prompt 和 DeepSeek
# =========================

def build_rag_prompt(question, retrieved_chunks):
    """
    构建 RAG Prompt。
    """
    context_parts = []

    for i, item in enumerate(retrieved_chunks, start=1):
        metadata = item["metadata"]
        content = item["content"]

        context_parts.append(
            f"[来源{i} | 文件：{metadata['filename']} | Chunk：{metadata['chunk_id']}]\n"
            f"{content}"
        )

    context_text = "\n\n".join(context_parts)

    prompt = f"""
你是一个严谨的文档问答助手。请只根据下面提供的“文档片段”回答用户问题。

重要要求：
1. 只能依据文档片段中的内容回答，不要编造文档中没有的信息。
2. 如果文档片段中没有足够信息，请明确回答“根据当前文档无法确定”。
3. 回答要结构清晰，适合中文阅读。
4. 回答中需要尽量标明依据来自哪个来源，例如“根据来源1”“结合来源2”。
5. 不要输出与问题无关的大段背景知识。

【文档片段】
{context_text}

【用户问题】
{question}

请按照下面格式回答：

一、问题理解
简要说明用户想问什么。

二、文档依据
说明答案依据了哪些来源片段。

三、总结回答
基于文档片段给出正式回答。

四、引用来源
列出使用到的来源编号。
"""
    return prompt.strip()


def call_deepseek_api(prompt, temperature=0.2):
    """
    调用 DeepSeek API。
    """
    client = get_deepseek_client()

    if client is None:
        raise ValueError("没有读取到 DEEPSEEK_API_KEY，请检查 .env 文件。")

    model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "你是一个严谨、准确、不会编造信息的中文文档问答助手。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_tokens=1200
    )

    return response.choices[0].message.content


def generate_rag_answer(question, retrieved_chunks, temperature=0.2):
    """
    生成 RAG 回答。
    """
    if not retrieved_chunks:
        return (
            "当前文档中没有检索到足够相关的内容，无法基于文档回答该问题。"
            "你可以尝试降低相似度阈值，或上传包含相关内容的文档。"
        ), ""

    prompt = build_rag_prompt(question, retrieved_chunks)
    answer = call_deepseek_api(prompt, temperature=temperature)

    return answer, prompt


# =========================
# 9. Streamlit 页面
# =========================

init_db()

if "index_info" not in st.session_state:
    st.session_state.index_info = None

if "current_file_key" not in st.session_state:
    st.session_state.current_file_key = None

if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""


st.title("📚 RAG 智能文档问答系统")
st.caption("V0.6：TXT/PDF/DOCX + 相似度阈值过滤 + 轻量重排序 + SQLite 历史记录")


with st.sidebar:
    st.header("系统设置")

    top_k = st.slider(
        "Top-K 检索数量",
        min_value=1,
        max_value=10,
        value=3
    )

    similarity_threshold = st.slider(
        "相似度阈值 similarity_threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.35,
        step=0.05
    )

    chunk_size = st.slider(
        "文本分块长度 chunk_size",
        min_value=100,
        max_value=1500,
        value=500,
        step=100
    )

    chunk_overlap = st.slider(
        "分块重叠长度 chunk_overlap",
        min_value=0,
        max_value=300,
        value=100,
        step=50
    )

    temperature = st.slider(
        "大模型 temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1
    )

    st.divider()
    st.markdown("### 当前开发进度")
    st.success("✅ TXT / PDF / DOCX 解析")
    st.success("✅ 文本清洗与 Chunk 切分")
    st.success("✅ SentenceTransformer Embedding")
    st.success("✅ Chroma 向量数据库")
    st.success("✅ 相似度阈值过滤")
    st.success("✅ 轻量 rerank 重排序")
    st.success("✅ DeepSeek API 问答")
    st.success("✅ SQLite 问答历史持久化")


left_col, right_col = st.columns([1, 1])

document_text = ""
cleaned_text = ""
chunks = []


with left_col:
    st.subheader("1. 上传文档并建立知识库索引")

    uploaded_files = st.file_uploader(
        "请选择要上传的文档，可多选",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True
    )

    all_chunks = []
    file_text_pairs = []

    if uploaded_files:
        st.success(f"已上传 {len(uploaded_files)} 个文件")

        for uploaded_file in uploaded_files:
            st.markdown(f"### 文件：{uploaded_file.name}")
            st.write("文件类型：", uploaded_file.type)
            st.write("文件大小：", round(uploaded_file.size / 1024, 2), "KB")

            try:
                document_text = read_uploaded_file(uploaded_file)
                cleaned_text = clean_text(document_text)
            except Exception as e:
                st.error(f"{uploaded_file.name} 解析失败：{e}")
                continue

            if not cleaned_text:
                st.warning(f"{uploaded_file.name} 未解析到有效文本。")
                continue

            file_text_pairs.append((uploaded_file.name, cleaned_text))

            try:
                file_chunks = split_text_into_chunks(
                    cleaned_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
            except ValueError as e:
                st.error(str(e))
                file_chunks = []

            for chunk in file_chunks:
                chunk["filename"] = uploaded_file.name

            all_chunks.extend(file_chunks)

            st.write("原始字符数：", len(document_text))
            st.write("清洗后字符数：", len(cleaned_text))
            st.write("文档行数：", len(cleaned_text.splitlines()))
            st.write("切分片段数：", len(file_chunks))

            with st.expander(f"查看 {uploaded_file.name} 内容预览"):
                st.text_area(
                    f"{uploaded_file.name} 前 3000 个字符：",
                    value=cleaned_text[:3000],
                    height=250
                )

        if file_text_pairs:
            kb_key = make_knowledge_base_key(file_text_pairs)
            collection_name = make_collection_name(kb_key)

            if st.session_state.current_file_key != kb_key:
                st.session_state.current_file_key = kb_key
                st.session_state.index_info = None

            st.subheader("知识库统计信息")
            st.write("文件数量：", len(file_text_pairs))
            st.write("总 Chunk 数：", len(all_chunks))

            with st.expander("查看前 10 个 Chunk"):
                for chunk in all_chunks[:10]:
                    st.markdown(f"**文件：{chunk['filename']}｜Chunk {chunk['chunk_id']}**")
                    st.caption(
                        f"位置：{chunk['start']} - {chunk['end']}，长度：{chunk['length']} 字符"
                    )
                    st.write(chunk["content"])
                    st.divider()

            build_index_button = st.button("建立多文档 Chroma 向量索引", type="primary")

            if build_index_button:
                if not all_chunks:
                    st.warning("当前没有可索引的文本片段。")
                else:
                    with st.spinner("正在为多个文档建立向量索引，长文档首次运行可能较慢..."):
                        try:
                            index_info = build_chroma_index(
                                chunks=all_chunks,
                                collection_name=collection_name
                            )
                            st.session_state.index_info = index_info
                            st.success(
                                f"多文档知识库索引建立成功，共写入 {index_info['count']} 个 Chunk。"
                            )
                        except Exception as e:
                            st.error(f"建立索引失败：{e}")

            if st.session_state.index_info is not None:
                st.info(
                    f"当前知识库索引：{st.session_state.index_info['collection_name']}，"
                    f"Chunk 数量：{st.session_state.index_info['count']}"
                )


with right_col:
    st.subheader("2. 智能问答")

    question = st.text_area(
        "请输入你想询问文档的问题：",
        placeholder="例如：这篇文档的核心内容是什么？"
    )

    ask_button = st.button("开始 RAG 问答", type="primary")

    if ask_button:
        if not uploaded_files:
            st.warning("请先上传至少一个文档。")
        elif not question.strip():
            st.warning("请输入问题。")
        elif st.session_state.index_info is None:
            st.warning("请先点击左侧“建立多Chroma 向量索引”。")
        else:
            with st.spinner("正在检索相关片段并调用 DeepSeek 生成回答..."):
                try:
                    retrieved_chunks = query_chroma(
                        collection_name=st.session_state.index_info["collection_name"],
                        question=question,
                        top_k=top_k,
                        similarity_threshold=similarity_threshold
                    )

                    answer, prompt = generate_rag_answer(
                        question=question,
                        retrieved_chunks=retrieved_chunks,
                        temperature=temperature
                    )

                    st.session_state.last_prompt = prompt

                    st.subheader("AI 正式回答")
                    st.write(answer)

                    st.subheader("引用来源")

                    sources_for_db = []

                    if retrieved_chunks:
                        for i, item in enumerate(retrieved_chunks, start=1):
                            metadata = item["metadata"]
                            similarity = item["similarity"]
                            distance = item["distance"]
                            keyword_score = item.get("keyword_score", 0.0)
                            final_score = item.get("final_score", similarity)

                            source_info = {
                                "source_index": i,
                                "filename": metadata["filename"],
                                "chunk_id": metadata["chunk_id"],
                                "similarity": round(similarity, 4),
                                "distance": round(distance, 4),
                                "keyword_score": round(keyword_score, 4),
                                "final_score": round(final_score, 4),
                                "content": item["content"]
                            }
                            sources_for_db.append(source_info)

                            st.info(
                                f"来源片段 {i}｜"
                                f"文件：{metadata['filename']}｜"
                                f"Chunk {metadata['chunk_id']}｜"
                                f"相似度：{similarity:.4f}｜"
                                f"关键词分：{keyword_score:.4f}｜"
                                f"重排序分：{final_score:.4f}｜"
                                f"距离：{distance:.4f}\n\n"
                                f"{item['content']}"
                            )
                    else:
                        st.warning("没有超过相似度阈值的引用片段。")

                    if prompt:
                        with st.expander("查看本次发送给大模型的 Prompt"):
                            st.text_area(
                                "RAG Prompt",
                                value=prompt,
                                height=400
                            )

                    save_qa_history(
                        filename=st.session_state.index_info["filename"],
                        question=question,
                        answer=answer,
                        top_k=top_k,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        similarity_threshold=similarity_threshold,
                        sources=sources_for_db
                    )

                    st.success("本次问答已保存到 SQLite 历史记录。")

                except Exception as e:
                    st.error(f"RAG 问答失败：{e}")


st.divider()
st.subheader("3. SQLite 问答历史")

history_col1, history_col2 = st.columns([1, 4])

with history_col1:
    if st.button("清空历史记录"):
        clear_qa_history()
        st.success("历史记录已清空，请刷新页面。")

with history_col2:
    st.caption("历史记录保存在本地 history.db 中，关闭系统后仍可保留。")

history = load_qa_history(limit=10)

if not history:
    st.write("暂无问答历史。")
else:
    for item in history:
        with st.expander(
            f"{item['created_at']}｜文件：{item['filename']}｜问题：{item['question']}"
        ):
            st.markdown("**回答：**")
            st.write(item["answer"])

            st.markdown("**参数：**")
            st.write(
                f"Top-K={item['top_k']}，"
                f"chunk_size={item['chunk_size']}，"
                f"overlap={item['chunk_overlap']}，"
                f"similarity_threshold={item['similarity_threshold']}"
            )

            if item["sources"]:
                st.markdown("**引用来源：**")
                for source in item["sources"]:
                    st.info(
                        f"来源{source['source_index']}｜"
                        f"文件：{source['filename']}｜"
                        f"Chunk {source['chunk_id']}｜"
                        f"相似度：{source['similarity']}｜"
                        f"重排序分：{source['final_score']}\n\n"
                        f"{source['content']}"
                    )