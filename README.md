
# 🤖 Multi-Agent RAG Intelligence System

An advanced Agentic RAG (Retrieval-Augmented Generation) system built with **LangGraph**, **LangChain**, and **Groq**. 

Unlike standard RAG chatbots that simply retrieve and generate, this system uses a **multi-agent architecture** with a self-correcting **Critic Loop** to prevent hallucinations and ensure high-quality, fact-based answers.

## 🧠 Architecture

The system orchestrates four specialized agents:

*   **Orchestrator Agent:** Dynamically routes queries to either a live Web Search Agent (Tavily API) or a local PDF Knowledge Agent (ChromaDB).
*   **Analysis Agent:** Extracts raw facts and reasoning from the retrieved context.
*   **Response Agent:** Drafts a professional, conversational answer based on the analysis.
*   **Critic Agent:** Fact-checks the drafted answer against the original context. If it hallucinates, it loops back to the Analysis Agent to try again.

## 🚀 Features

*   **Agentic Self-Correction:** Uses conditional edge routing to automatically retry failed generations.
*   **Local Vector Storage:** Uses ChromaDB and HuggingFace Embeddings for fast, local document retrieval.
*   **Lightning Fast LLM:** Powered by Groq (`openai/gpt-oss-120b`).
*   **Full Observability:** Integrated with LangSmith to trace agent execution, latency, and token usage.
*   **Automated Evaluation:** Includes an `evaluate.py` script to measure Answer Relevance and Hallucination Rates.
*   **Streamlit UI:** A clean, interactive frontend with real-time agent status updates and an Evaluation Metrics dashboard.

## 🛠️ Tech Stack

*   **Orchestration:** LangGraph, LangChain
*   **LLM:** Groq API
*   **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
*   **Vector DB:** ChromaDB
*   **Web Search:** Tavily API
*   **Frontend:** Streamlit
*   **Observability:** LangSmith

## 📦 How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Aikaksh-Singh-Routela/multi-agent-rag.git
   cd multi-agent-rag


   ## 🚀 Features

*   **Agentic Self-Correction:** Uses conditional edge routing to automatically retry failed generations.
*   **Local Vector Storage:** Uses ChromaDB and HuggingFace Embeddings for fast, local document retrieval.
*   **Lightning Fast LLM:** Powered by Groq (`openai/gpt-oss-120b`).
*   **Full Observability:** Integrated with LangSmith to trace agent execution, latency, and token usage.
*   **Automated Evaluation:** Includes an `evaluate.py` script to measure Answer Relevance and Hallucination Rates.
*   **Streamlit UI:** A clean, interactive frontend with real-time agent status updates and an Evaluation Metrics dashboard.

### 📸 App Preview

![Streamlit UI Demo 1](<img width="1475" height="784" alt="0" src="https://github.com/user-attachments/assets/35011270-4f3e-470c-b341-8fc262564e50" />
)

![Streamlit UI Demo 2](<img width="1475" height="785" alt="1" src="https://github.com/user-attachments/assets/ff7abff5-e21b-4fd8-9e0a-bfc190eb1ffe" />
)
*The main interface answering a query based on live web search.*

![Streamlit UI Demo 3](<img width="1471" height="703" alt="946658356_1857398575304742_2157194572037432108_n" src="https://github.com/user-attachments/assets/9203c4b8-b399-43a7-9bcc-9f4d81939dab" />
)
*The built-in Evaluation Dashboard showing latency and hallucination checks.*
