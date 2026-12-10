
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


![Main UI - Dark Knight Query](https://github.com/user-attachments/assets/2ced1891-f385-4e52-972e-3b5c6dcc3e25)
*The main interface answering a query using the Web Search Agent.*

<img width="1475" height="785" alt="1" src="https://github.com/user-attachments/assets/21629a7a-6161-475f-918a-067441af5221" />


*The built-in Evaluation Dashboard showing latency and hallucination checks.*

<img width="1471" height="703" alt="946658356_1857398575304742_2157194572037432108_n" src="https://github.com/user-attachments/assets/0adcfee5-37ba-48e6-ba7c-07a93f34f1b7" />

*Backend observability using LangSmith to trace agent execution, latency, and token usage.*
