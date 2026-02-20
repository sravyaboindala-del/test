# 🏦 Loan Product Information Assistant

A **RAG-powered chatbot** that helps customers with loan eligibility criteria, documentation requirements, and process explanations — reducing call center load.

Built with **Streamlit** + **LangChain** + **ChromaDB** + **OpenAI**.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_API_BASE=https://your-genai-lab-endpoint    # Only if using Gen AI Lab gateway
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-large
```

**On Gen AI Lab:** The API keys and endpoints are pre-provisioned. Ask your SPOC for the gateway URL.

### 3. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 📁 Project Structure

```
loan-product-assistant/
├── app.py                  # Main Streamlit + RAG application
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .env                    # API configuration (create this)
├── data/                   # Loan product documents
│   ├── home_loan.txt       # Home loan brochure & eligibility
│   ├── personal_loan.txt   # Personal loan details
│   ├── auto_loan.txt       # Auto/vehicle loan details
│   └── faq.txt             # Frequently asked questions
└── chroma_db/              # Vector store (auto-created)
```

---

## 🏗️ How It Works

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────┐
│  Loan Documents  │────▶│  Text Splitter   │────▶│  Embeddings   │
│  (.txt files)    │     │  (800 char chunks)│     │  (OpenAI)     │
└─────────────────┘     └──────────────────┘     └───────┬───────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌───────────────┐
│  User Question   │────▶│  Retriever (MMR) │────▶│  ChromaDB     │
│                  │     │  Top-5 chunks    │     │  Vector Store  │
└─────────────────┘     └───────┬──────────┘     └───────────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │  LLM (GPT-4o-mini)│
                        │  + Context + Chat │
                        │  History          │
                        └───────┬──────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │  Structured       │
                        │  Answer + Sources │
                        └──────────────────┘
```

1. **Document Loading** — Reads all `.txt` files from `data/` folder
2. **Chunking** — Splits documents into 800-character chunks with 150-char overlap
3. **Embedding** — Converts chunks to vectors using OpenAI `text-embedding-3-large`
4. **Storage** — Stores vectors in ChromaDB (persisted to disk)
5. **Retrieval** — On user query, retrieves top-5 relevant chunks using MMR
6. **Generation** — Passes context + question to GPT-4o-mini for a structured answer
7. **Memory** — Maintains last 5 conversation turns for context-aware follow-ups

---

## ✨ Features

- 💬 **Chat Interface** — Natural conversation with follow-up questions
- 🔍 **Smart Retrieval** — MMR-based retrieval for diverse, relevant results
- 📄 **Source Attribution** — See which documents were used for each answer
- 📤 **Document Upload** — Add new loan documents on the fly
- 🧠 **Conversation Memory** — Remembers context from recent exchanges
- ⚡ **Quick Questions** — One-click common queries for easy exploration
- 🎨 **Polished UI** — Professional banking-themed interface

---

## 📊 Expected Output

The assistant provides:
- ✅ **Clear eligibility explanations** — Structured criteria by applicant type
- 📋 **Required documents checklist** — Easy-to-follow document lists
- ➡️ **Next steps recommendation** — Actionable guidance on what to do next

---

## 🔧 Customization

### Adding New Loan Products
1. Create a new `.txt` file in the `data/` folder with the product details
2. Restart the app — documents are auto-indexed on startup

### Changing the LLM Model
Update the `.env` file:
```env
CHAT_MODEL=gpt-4o          # For more detailed answers
CHAT_MODEL=gpt-35-turbo    # For faster, cheaper responses
```

### Using Ollama (Local Models)
To use a local model via Ollama, modify `app.py` to use `ChatOllama` from `langchain_community`:
```python
from langchain_community.chat_models import ChatOllama
llm = ChatOllama(model="llama3.2:3b", temperature=0.2)
```

---

## 👥 Team

- Built for **AI Fridays Hackathon** — TCS
- Solution for: *Loan Product Information Assistant* use case

---

## 📞 Support

For technical issues with Gen AI Lab access, contact your regional SPOC.
