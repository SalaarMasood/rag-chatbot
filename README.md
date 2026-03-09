# RAG-Based Chatbot System — CS6303 Programming Assignment 1

A two-part project that builds **Retrieval-Augmented Generation (RAG) chatbots** using LangChain, Pinecone, and HuggingFace, developed for the **Large Language Models (CS6303)** course at **LUMS**.

---

## Overview

| Component | Description |
|-----------|-------------|
| **Part A** | Simple RAG chatbot that answers questions from the LUMS Student Handbook |
| **Part B** | Advanced research assistant chatbot with multi-source retrieval (papers, Wikipedia, general) |
| **Interface** | Streamlit-based conversational UI for the research chatbot |

---

## Architecture

```
User Query
    │
    ▼
┌──────────────┐
│  Classifier  │  (LLM-based intent detection)
│    Chain      │
└──────┬───────┘
       │
       ├── PAPER ──────► Paper Retrieval Chain (Pinecone vector store)
       │
       ├── WIKIPEDIA ──► Wikipedia Retrieval Chain (LangChain WikipediaLoader)
       │
       └── GENERAL ────► General LLM Chain (direct inference)
       │
       ▼
┌──────────────┐
│   Response   │  (with caching & conversation memory)
└──────────────┘
```

---

## Part A — Handbook RAG Chatbot

Builds a chatbot that answers questions based on the **LUMS Undergraduate Student Handbook** using a standard RAG pipeline:

1. **Document Loading** — Loads a PDF handbook using `PyMuPDFLoader` and splits it into chunks
2. **Embedding & Storage** — Generates embeddings via `HuggingFaceEmbeddings` and stores them in a Pinecone vector store
3. **Retrieval** — Uses cosine similarity-based retrieval to fetch the top-2 most relevant pages
4. **Generation** — Chains the retriever with `Mixtral-8x7B-Instruct-v0.1` via a prompt template using LangChain's LCEL
5. **Dynamic Routing** — Implements a classifier chain that routes academic/grading queries to the RAG chain and general queries to a standalone LLM chain

---

## Part B — Research Assistant Chatbot

A more advanced `ResearchChatbot` class that extends the RAG architecture with multiple knowledge sources:

### Key Features

- **Multi-Source Retrieval** — Dynamically routes queries to:
  - 📄 **Research Papers** — Retrieves from a Pinecone index of embedded PDF research papers
  - 🌐 **Wikipedia** — Fetches live Wikipedia articles using the `WikipediaLoader`
  - 💬 **General Knowledge** — Falls back to direct LLM inference for general questions
- **Conversation Memory** — Maintains history of previous prompts and responses, allowing follow-up questions
- **Response Caching** — Caches previous query-response pairs to avoid redundant LLM inference and improve response times
- **Stop-Word Filtering** — Preprocesses queries by removing stop words using NLTK for better retrieval accuracy

### Research Papers Used

- *Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation*
- *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing*
- *Improving Vision-Inspired Keyword Spotting Using Dynamic Module Skipping in Streaming Conformer Encoder*
- *Large Language Models Understand and Can Be Enhanced by Emotional Stimuli*

---

## Streamlit Interface

The project includes a conversational web interface built with **Streamlit**, providing a chat-style UI to interact with the research chatbot in real-time.

Run it with:

```bash
python -m streamlit run 26100149_interface.py
```

---

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| [LangChain](https://python.langchain.com/) | LLM application framework (chains, prompts, retrievers, LCEL) |
| [Pinecone](https://www.pinecone.io/) | Serverless vector database for storing and querying embeddings |
| [HuggingFace](https://huggingface.co/) | LLM hosting (`Mixtral-8x7B-Instruct-v0.1`) and embedding models |
| [Streamlit](https://streamlit.io/) | Web-based conversational UI |
| [NLTK](https://www.nltk.org/) | Natural language preprocessing (stop-word removal) |
| [PyMuPDF / PyPDF](https://pymupdf.readthedocs.io/) | PDF document loading |

---

## Setup

### 1. Install Dependencies

```bash
pip install langchain langchain-community langchain-huggingface langchain-pinecone pinecone-client python-dotenv streamlit pymupdf nltk wikipedia
```

### 2. Configure API Keys

Create a `.env` file in the project root:

```env
HUGGINGFACE_API_KEY=your_huggingface_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

### 3. Run the Notebooks

Open and run `26100149_PA1_A.ipynb` (Part A) and `26100149_PA1_B.ipynb` (Part B) in Jupyter Notebook.

### 4. Launch the Streamlit Interface

```bash
python -m streamlit run 26100149_interface.py
```

---

## Project Structure

```
26100149_PA1/
├── 26100149_PA1_A.ipynb      # Part A notebook — Handbook RAG Chatbot
├── 26100149_PA1_A.py         # Part A as Python script
├── 26100149_PA1_B.ipynb      # Part B notebook — Research Assistant Chatbot
├── 26100149_PA1_B.py         # Part B as Python script
├── 26100149_interface.py     # Streamlit UI for the research chatbot
└── README.md                 # This file
```

---

## Author

**Salaar Masood** — Roll Number: 26100149  
LUMS — 5th Semester, CS6303 (Large Language Models)
