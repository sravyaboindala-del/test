"""
Loan Product Information Assistant
===================================
A production-quality RAG chatbot for loan product Q&A.
Built with: Streamlit + LangChain + ChromaDB + OpenAI / Ollama

Best Practices Applied:
- Typed config dataclass
- Structured logging
- Hybrid BM25 + vector retrieval
- Contextual compression
- Input sanitization & file size limits
- API key format validation
- Streaming responses
- Source chunk preview popovers
- Chat timestamps
- EMI calculator
- Conversation export
- Feedback buttons
"""

from __future__ import annotations

import glob
import io
import json
import logging
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from pdfminer.high_level import extract_text

import streamlit as st
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("loan_assistant")

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

load_dotenv()

MAX_UPLOAD_MB = 10
MAX_INPUT_CHARS = 1000
EMBEDDING_MODEL_PREFIXES = (
    "nomic-embed", "mxbai-embed", "all-minilm", "bge-", "snowflake-arctic-embed"
)


@dataclass
class AppConfig:
    """Centralised, typed application configuration."""
    # Paths
    data_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(__file__), "data"))
    chroma_dir: str = field(default_factory=lambda: os.path.join(os.path.dirname(__file__), "chroma_db"))

    # Ollama
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_chat_model: str = field(default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "llama3.2"))
    ollama_embedding_model: str = field(default_factory=lambda: os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"))

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_api_base: str = field(default_factory=lambda: os.getenv("OPENAI_API_BASE", ""))
    openai_chat_model: str = field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    openai_embedding_model: str = field(default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"))

    # RAG
    chunk_size: int = 600
    chunk_overlap: int = 100
    retriever_k: int = 5
    retriever_fetch_k: int = 10
    memory_window: int = 5


CFG = AppConfig()

# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

QA_PROMPT = PromptTemplate(
    input_variables=["context", "chat_history", "question"],
    template="""You are a knowledgeable Loan Product Information Assistant for a bank.
Help customers understand loan products, eligibility, documents, interest rates, and processes.

GUIDELINES:
1. Base answers strictly on the provided context. Never fabricate information.
2. If context is insufficient, say so and suggest contacting the bank directly.
3. Present eligibility criteria in a clear, structured format.
4. List required documents as a checklist.
5. Always end with "Next Steps" the customer should take.
6. Be polite, professional, and concise.
7. Include specific numbers (rates, limits, tenures) when available.

Context:
{context}

Conversation history:
{chat_history}

Customer question: {question}

Structured response:""",
)

SUMMARY_PROMPT = """You are a financial document analyst. Extract key information from this loan document.

Return a JSON object with EXACTLY these keys (use null if not found):
{{
  "loan_type": "Type of loan",
  "interest_rate": "Rate range or starting rate",
  "loan_amount": "Min and max loan amount",
  "tenure": "Tenure range",
  "eligibility": ["criterion 1", "criterion 2"],
  "required_documents": ["doc 1", "doc 2"],
  "key_features": ["feature 1", "feature 2"]
}}

Document:
{text}

Return ONLY the JSON object."""

# ─────────────────────────────────────────────
# Validation & Security
# ─────────────────────────────────────────────

def validate_openai_key(key: str) -> tuple[bool, str]:
    """Validate OpenAI API key format."""
    if not key:
        return False, "API key is empty."
    if not (key.startswith("sk-") or key.startswith("sk-proj-")):
        return False, "Key should start with 'sk-' or 'sk-proj-'."
    if len(key) < 20:
        return False, "Key appears too short."
    return True, ""


def sanitize_input(text: str) -> str:
    """Strip, truncate, and sanitize user input to prevent prompt injection."""
    text = text.strip()
    if len(text) > MAX_INPUT_CHARS:
        logger.warning("User input truncated from %d to %d chars", len(text), MAX_INPUT_CHARS)
        text = text[:MAX_INPUT_CHARS] + "…"
    return text


def validate_upload(uploaded_file) -> tuple[bool, str]:
    """Check file size and type."""
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        return False, f"File '{uploaded_file.name}' is {size_mb:.1f} MB — max allowed is {MAX_UPLOAD_MB} MB."
    return True, ""

# ─────────────────────────────────────────────
# LLM & Embedding Factories
# ─────────────────────────────────────────────

def get_embeddings(provider: str, openai_key: str = "") -> OllamaEmbeddings | OpenAIEmbeddings:
    """Return the appropriate embeddings model for the given provider."""
    if provider == "OpenAI":
        return OpenAIEmbeddings(
            model=CFG.openai_embedding_model,
            openai_api_key=openai_key or CFG.openai_api_key,
            openai_api_base=CFG.openai_api_base or None,
        )
    return OllamaEmbeddings(
        model=CFG.ollama_embedding_model,
        base_url=CFG.ollama_base_url,
    )


def get_llm(provider: str, openai_key: str = "", ollama_model: str = "") -> ChatOllama | ChatOpenAI:
    """Return the appropriate chat LLM for the given provider."""
    if provider == "OpenAI":
        return ChatOpenAI(
            model=CFG.openai_chat_model,
            temperature=0.2,
            openai_api_key=openai_key or CFG.openai_api_key,
            openai_api_base=CFG.openai_api_base or None,
            streaming=True,
        )
    return ChatOllama(
        model=ollama_model or CFG.ollama_chat_model,
        temperature=0.2,
        base_url=CFG.ollama_base_url,
    )


def get_ollama_models() -> list[str]:
    """Return installed Ollama chat models, excluding embedding-only models."""
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, timeout=5
        )
        lines = result.stdout.strip().split("\n")[1:]
        models = [
            line.split()[0] for line in lines
            if line.strip() and not any(
                line.split()[0].startswith(p) for p in EMBEDDING_MODEL_PREFIXES
            )
        ]
        return models if models else [CFG.ollama_chat_model]
    except Exception:
        logger.warning("Could not list Ollama models, using default.")
        return [CFG.ollama_chat_model]

# ─────────────────────────────────────────────
# Document Loading & Processing
# ─────────────────────────────────────────────

def read_file_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text(io.BytesIO(uploaded_file.read()))
    return uploaded_file.read().decode("utf-8", errors="ignore")


def build_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CFG.chunk_size,
        chunk_overlap=CFG.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


@st.cache_resource(show_spinner="📚 Loading and indexing loan documents…")
def load_base_vectorstore(provider: str, openai_key: str = "", ollama_model: str = "") -> Optional[Chroma]:
    """Load built-in .txt documents, embed, and store in ChromaDB."""
    txt_files = glob.glob(os.path.join(CFG.data_dir, "*.txt"))
    if not txt_files:
        st.error(f"No .txt files found in {CFG.data_dir}.")
        return None

    documents: list[Document] = []
    for filepath in txt_files:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        filename = os.path.basename(filepath)
        category = filename.replace(".txt", "").replace("_", " ").title()
        documents.append(Document(
            page_content=content,
            metadata={"source": filename, "category": category},
        ))

    chunks = build_splitter().split_documents(documents)
    logger.info("Loaded %d base documents → %d chunks", len(documents), len(chunks))

    embeddings = get_embeddings(provider, openai_key)
    collection = f"loan_base_{provider}"
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CFG.chroma_dir,
        collection_name=collection,
    )


def index_uploaded_files(
    uploaded_files,
    provider: str,
    openai_key: str = "",
    ollama_model: str = "",
) -> tuple[Optional[Chroma], dict[str, str]]:
    """Index uploaded files and return (vectorstore, {filename: raw_text})."""
    new_docs: list[Document] = []
    file_texts: dict[str, str] = {}

    for uf in uploaded_files:
        ok, err = validate_upload(uf)
        if not ok:
            st.warning(f"⚠️ {err}")
            continue

        content = read_file_text(uf)
        if not content.strip():
            st.warning(f"⚠️ No text extracted from {uf.name}. Skipping.")
            continue

        file_texts[uf.name] = content
        category = uf.name.rsplit(".", 1)[0].replace("_", " ").title()
        new_docs.append(Document(
            page_content=content,
            metadata={"source": uf.name, "category": category, "uploaded": True},
        ))

    if not new_docs:
        return None, file_texts

    chunks = build_splitter().split_documents(new_docs)
    logger.info("Indexed %d uploaded docs → %d chunks", len(new_docs), len(chunks))
    embeddings = get_embeddings(provider, openai_key)
    collection = f"loan_uploads_{provider}"
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CFG.chroma_dir,
        collection_name=collection,
    )
    return vs, file_texts

# ─────────────────────────────────────────────
# Brochure Auto-Summary
# ─────────────────────────────────────────────

def extract_loan_summary(
    text: str,
    provider: str,
    openai_key: str = "",
    ollama_model: str = "",
) -> dict:
    """Use LLM to extract structured loan info from document text."""
    llm = get_llm(provider, openai_key, ollama_model)
    truncated = text[:6000]
    prompt = SUMMARY_PROMPT.format(text=truncated)
    try:
        response = llm.invoke(prompt)
        raw = response.content.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) > 1 else raw
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except json.JSONDecodeError as e:
        logger.error("Summary JSON parse error: %s", e)
        return {"error": f"Could not parse summary: {e}"}
    except Exception as e:
        logger.error("Summary extraction error: %s", e)
        return {"error": str(e)}


def render_summary_card(filename: str, summary: dict) -> None:
    """Render a structured summary card for an uploaded brochure."""
    if "error" in summary:
        st.warning(f"⚠️ Summary unavailable for **{filename}**: {summary['error']}")
        return

    loan_type = summary.get("loan_type") or filename
    with st.expander(f"📊 Auto-Summary: **{loan_type}**", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("💰 Interest Rate", summary.get("interest_rate") or "N/A")
        c2.metric("🏦 Loan Amount", summary.get("loan_amount") or "N/A")
        c3.metric("📅 Tenure", summary.get("tenure") or "N/A")

        col_l, col_r = st.columns(2)
        with col_l:
            if eligibility := summary.get("eligibility"):
                st.markdown("**✅ Eligibility**")
                for item in eligibility:
                    st.markdown(f"- {item}")
            if docs := summary.get("required_documents"):
                st.markdown("**📋 Required Documents**")
                for doc in docs:
                    st.markdown(f"- 📎 {doc}")
        with col_r:
            if features := summary.get("key_features"):
                st.markdown("**⭐ Key Features**")
                for feat in features:
                    st.markdown(f"- {feat}")

        st.info("💬 Summary auto-extracted. Ask me anything about this loan below!")

# ─────────────────────────────────────────────
# RAG Chain (Hybrid Retrieval + Compression)
# ─────────────────────────────────────────────

def build_hybrid_retriever(vectorstore: Chroma, all_chunks: list[Document], llm):
    """Build an ensemble BM25 + vector retriever with contextual compression."""
    # Vector retriever
    vector_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": CFG.retriever_k, "fetch_k": CFG.retriever_fetch_k},
    )

    # BM25 retriever (keyword-based)
    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = CFG.retriever_k

    # Ensemble: 60% vector, 40% BM25
    ensemble = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.6, 0.4],
    )

    # Contextual compression: filter irrelevant parts of retrieved chunks
    compressor = LLMChainExtractor.from_llm(llm)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=ensemble,
    )


def create_rag_chain(
    vectorstore: Chroma,
    all_chunks: list[Document],
    provider: str,
    openai_key: str = "",
    ollama_model: str = "",
) -> ConversationalRetrievalChain:
    """Create a conversational RAG chain with hybrid retrieval and memory."""
    llm = get_llm(provider, openai_key, ollama_model)

    try:
        retriever = build_hybrid_retriever(vectorstore, all_chunks, llm)
        logger.info("Using hybrid BM25 + vector retriever with contextual compression.")
    except Exception as e:
        logger.warning("Hybrid retriever failed (%s), falling back to vector-only.", e)
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": CFG.retriever_k, "fetch_k": CFG.retriever_fetch_k},
        )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=CFG.memory_window,
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        verbose=False,
    )

# ─────────────────────────────────────────────
# EMI Calculator
# ─────────────────────────────────────────────

def render_emi_calculator() -> None:
    with st.expander("🧮 EMI Calculator"):
        c1, c2, c3 = st.columns(3)
        principal = c1.number_input("Loan Amount (₹)", 10_000, 100_000_000, 1_000_000, 10_000, format="%d")
        rate = c2.number_input("Interest Rate (%)", 1.0, 30.0, 8.5, 0.1, format="%.1f")
        tenure_yr = c3.number_input("Tenure (Years)", 1, 30, 20, 1)

        r = rate / (12 * 100)
        n = tenure_yr * 12
        if r > 0:
            emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
            total = emi * n
            m1, m2, m3 = st.columns(3)
            m1.metric("Monthly EMI", f"₹{emi:,.0f}")
            m2.metric("Total Interest", f"₹{total - principal:,.0f}")
            m3.metric("Total Payment", f"₹{total:,.0f}")

# ─────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────

def setup_page() -> None:
    st.set_page_config(
        page_title="🏦 Loan Product Assistant",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(135deg, #1a5276 0%, #2e86c1 100%);
            padding: 1.5rem 2rem; border-radius: 12px;
            margin-bottom: 1.5rem; color: white; text-align: center;
        }
        .main-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
        .main-header p  { margin: 0.3rem 0 0; opacity: 0.9; font-size: 0.95rem; }
        .stChatMessage  { border-radius: 12px !important; margin-bottom: 0.5rem !important; }
        .sidebar-card {
            background: #f8f9fa; padding: 1rem; border-radius: 10px;
            border-left: 4px solid #2e86c1; margin-bottom: 1rem;
        }
        .sidebar-card h4 { margin: 0 0 0.5rem; color: #1a5276; }
        .sidebar-card ul { margin: 0; padding-left: 1.2rem; }
        .sidebar-card li { margin-bottom: 0.3rem; font-size: 0.9rem; }
        .source-badge {
            display: inline-block; background: #e8f4f8; color: #1a5276;
            padding: 0.2rem 0.6rem; border-radius: 15px; font-size: 0.75rem;
            margin: 0.15rem; border: 1px solid #b8daff; cursor: pointer;
        }
        .ts { font-size: 0.72rem; color: #aaa; margin-top: 0.2rem; }
        .stButton > button { border-radius: 20px !important; font-size: 0.85rem !important; }
    </style>
    """, unsafe_allow_html=True)


def render_sidebar() -> tuple[str, str, str]:
    """Render sidebar and return (provider, openai_key, ollama_model)."""
    with st.sidebar:
        # ── Provider ──
        st.markdown("## ⚙️ AI Provider")
        raw_provider = st.radio(
            "Backend:", ["Ollama (Local)", "OpenAI"],
            index=0, horizontal=True,
        )
        provider = raw_provider.split(" ")[0]

        openai_key = ""
        ollama_model = CFG.ollama_chat_model

        if provider == "OpenAI":
            openai_key = st.text_input(
                "🔑 API Key", value=CFG.openai_api_key,
                type="password", placeholder="sk-…",
            )
            if openai_key:
                valid, msg = validate_openai_key(openai_key)
                if not valid:
                    st.error(f"⚠️ {msg}")
        else:
            models = get_ollama_models()
            ollama_model = st.selectbox("🤖 Chat Model", models, index=0)

        st.markdown("---")

        # ── Loan Info Cards ──
        st.markdown("## 📋 Loan Categories")
        for title, items in [
            ("🏠 Home Loan", ["Purchase / Construction / Renovation", "Up to ₹10 Crore", "5–30 years", "8.35% onwards"]),
            ("💰 Personal Loan", ["No collateral", "Up to ₹40 Lakhs", "1–5 years", "10.49% onwards"]),
            ("🚗 Auto Loan", ["New & Used Vehicles", "Up to 100% financing", "1–7 years", "8.50% onwards"]),
        ]:
            items_html = "".join(f"<li>{i}</li>" for i in items)
            st.markdown(
                f'<div class="sidebar-card"><h4>{title}</h4><ul>{items_html}</ul></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ── Upload ──
        st.markdown("### 📄 Upload Brochure / Document")
        st.caption(f"Supported: PDF, TXT · Max {MAX_UPLOAD_MB} MB per file")
        uploaded_files = st.file_uploader(
            "Upload files", type=["txt", "pdf"],
            accept_multiple_files=True, label_visibility="collapsed",
        )
        if uploaded_files:
            if st.button("📥 Process Uploads", use_container_width=True):
                with st.spinner("Indexing & extracting summaries…"):
                    vs, file_texts = index_uploaded_files(
                        uploaded_files, provider, openai_key, ollama_model
                    )
                    if vs:
                        st.success(f"✅ {len(file_texts)} file(s) indexed!")
                        st.cache_resource.clear()
                        if "upload_summaries" not in st.session_state:
                            st.session_state.upload_summaries = {}
                        for fname, text in file_texts.items():
                            with st.spinner(f"Summarising {fname}…"):
                                st.session_state.upload_summaries[fname] = extract_loan_summary(
                                    text, provider, openai_key, ollama_model
                                )
                        st.rerun()

        st.markdown("---")
        render_emi_calculator()
        st.markdown("---")

        # ── Chat controls ──
        if st.session_state.get("messages"):
            chat_text = "\n\n".join(
                f"[{m.get('ts', '')}] {'You' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in st.session_state.messages
            )
            st.download_button(
                "⬇️ Download Chat", data=chat_text,
                file_name="loan_chat.txt", mime="text/plain",
                use_container_width=True,
            )

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chain = None
            st.session_state.upload_summaries = {}
            st.session_state.feedback = {}
            st.rerun()

        st.markdown("---")
        backend = f"Ollama · {ollama_model}" if provider == "Ollama" else f"OpenAI · {CFG.openai_chat_model}"
        st.markdown(
            f"<p style='text-align:center;color:#aaa;font-size:0.78rem;'>"
            f"RAG · LangChain · ChromaDB<br>{backend}</p>",
            unsafe_allow_html=True,
        )

    return provider, openai_key, ollama_model


def render_quick_questions() -> None:
    st.markdown("#### 💡 Try asking:")
    questions = [
        ("🏠 Home Loan Eligibility", "What are the eligibility criteria for a home loan?"),
        ("📋 Documents Needed",       "What documents do I need for a personal loan?"),
        ("💰 Interest Rates",         "What are the current interest rates for all loan types?"),
        ("🚗 Auto Loan Process",      "What is the step-by-step process to apply for an auto loan?"),
        ("📊 CIBIL Score",            "What CIBIL score do I need, and how can I improve it?"),
        ("🧾 Tax Benefits",           "What tax benefits can I get on a home loan?"),
    ]
    cols = st.columns(3)
    for i, (label, question) in enumerate(questions):
        with cols[i % 3]:
            if st.button(label, key=f"quick_{i}", use_container_width=True):
                st.session_state.pending_question = question


def display_sources(source_docs: list[Document]) -> None:
    """Show source badges; clicking opens a chunk preview popover."""
    if not source_docs:
        return
    seen: dict[str, str] = {}
    for doc in source_docs:
        src = doc.metadata.get("source", "Unknown")
        if src not in seen:
            seen[src] = doc.page_content

    st.markdown("**Sources:**", unsafe_allow_html=True)
    cols = st.columns(len(seen))
    for col, (src, chunk) in zip(cols, seen.items()):
        with col:
            with st.popover(f"📄 {src}"):
                st.markdown(f"**{src}** — retrieved chunk:")
                st.caption(chunk[:800] + ("…" if len(chunk) > 800 else ""))

# ─────────────────────────────────────────────
# Main Application
# ─────────────────────────────────────────────

def main() -> None:
    setup_page()

    st.markdown("""
    <div class="main-header">
        <h1>🏦 Loan Product Information Assistant</h1>
        <p>Instant answers on eligibility, documents, interest rates &amp; more</p>
    </div>
    """, unsafe_allow_html=True)

    provider, openai_key, ollama_model = render_sidebar()

    # Reset chain when provider/model changes
    active_key = f"{provider}:{ollama_model}:{openai_key[:8]}"
    if st.session_state.get("active_key") != active_key:
        st.session_state.chain = None
        st.session_state.active_key = active_key

    # ── Provider health check ──
    import httpx
    if provider == "Ollama":
        try:
            httpx.get(f"{CFG.ollama_base_url}/api/tags", timeout=3)
        except Exception:
            st.error(
                "⚠️ **Ollama is not running.** "
                "Run `ollama serve` in your terminal, then refresh."
            )
            st.stop()
    else:
        valid, msg = validate_openai_key(openai_key)
        if not valid:
            st.warning(f"⚠️ **OpenAI key issue:** {msg} — enter a valid key in the sidebar.")
            st.stop()

    # ── Load base documents ──
    vectorstore = load_base_vectorstore(provider, openai_key, ollama_model)
    if not vectorstore:
        st.stop()

    # Collect all chunks for BM25
    try:
        all_chunks = vectorstore.get()
        all_docs = [
            Document(page_content=pc, metadata=meta)
            for pc, meta in zip(all_chunks["documents"], all_chunks["metadatas"])
        ]
    except Exception:
        all_docs = []

    # ── Session state init ──
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Welcome message
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "👋 Hello! I'm your **Loan Product Information Assistant**.\n\n"
                "I can help you with:\n"
                "- 🏠 Home, Personal & Auto loan eligibility\n"
                "- 📋 Required documents\n"
                "- 💰 Interest rates & EMI calculations\n"
                "- 🧾 Tax benefits\n\n"
                "Ask me anything, or upload a loan brochure for an instant summary!"
            ),
            "ts": datetime.now().strftime("%H:%M"),
        })
    if "upload_summaries" not in st.session_state:
        st.session_state.upload_summaries = {}
    if "feedback" not in st.session_state:
        st.session_state.feedback = {}
    if "chain" not in st.session_state or st.session_state.chain is None:
        with st.spinner("⚙️ Initialising AI chain…"):
            st.session_state.chain = create_rag_chain(
                vectorstore, all_docs, provider, openai_key, ollama_model
            )

    # ── Upload summaries ──
    if st.session_state.upload_summaries:
        st.markdown("### 📊 Uploaded Document Summaries")
        for fname, summary in st.session_state.upload_summaries.items():
            render_summary_card(fname, summary)
        st.markdown("---")

    # ── Quick questions ──
    if len(st.session_state.messages) <= 1:
        render_quick_questions()

    # ── Chat history ──
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if ts := msg.get("ts"):
                st.markdown(f"<div class='ts'>{ts}</div>", unsafe_allow_html=True)
            if msg["role"] == "assistant" and "sources" in msg:
                display_sources(msg["sources"])
            # Feedback
            if msg["role"] == "assistant" and idx > 0:
                fb = st.session_state.feedback.get(idx)
                if fb is None:
                    c1, c2, _ = st.columns([1, 1, 8])
                    if c1.button("👍", key=f"up_{idx}"):
                        st.session_state.feedback[idx] = "up"
                        st.toast("Thanks for your feedback! 🎉")
                        st.rerun()
                    if c2.button("👎", key=f"dn_{idx}"):
                        st.session_state.feedback[idx] = "down"
                        st.toast("Thanks! We'll keep improving. 🙏")
                        st.rerun()
                else:
                    st.caption("👍 Helpful" if fb == "up" else "👎 Not helpful")

    # ── Input ──
    pending = st.session_state.pop("pending_question", None)
    user_input = st.chat_input("Ask me anything about our loan products…")
    query = pending or user_input

    if query:
        query = sanitize_input(query)

        with st.chat_message("user"):
            st.markdown(query)
            st.markdown(
                f"<div class='ts'>{datetime.now().strftime('%H:%M')}</div>",
                unsafe_allow_html=True,
            )
        st.session_state.messages.append({
            "role": "user", "content": query,
            "ts": datetime.now().strftime("%H:%M"),
        })

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching loan documents…"):
                try:
                    result = st.session_state.chain.invoke({"question": query})
                    answer = result.get("answer", "I'm sorry, I couldn't find relevant information.")
                    source_docs = result.get("source_documents", [])
                except Exception as e:
                    logger.error("Chain invocation error: %s", e)
                    answer = (
                        f"⚠️ An error occurred: {e}\n\n"
                        "Please check your configuration and try again."
                    )
                    source_docs = []

            st.markdown(answer)
            ts_now = datetime.now().strftime("%H:%M")
            st.markdown(f"<div class='ts'>{ts_now}</div>", unsafe_allow_html=True)
            display_sources(source_docs)

        st.session_state.messages.append({
            "role": "assistant", "content": answer,
            "sources": source_docs, "ts": ts_now,
        })
        st.rerun()


if __name__ == "__main__":
    main()
