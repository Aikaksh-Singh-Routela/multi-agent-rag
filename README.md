🤖 Multi-Agent RAG Intelligence System
An advanced Agentic RAG (Retrieval-Augmented Generation) system built with LangGraph, LangChain, and Groq.

Unlike standard RAG chatbots that simply retrieve and generate, this system uses a multi-agent architecture with a self-correcting Critic Loop to prevent hallucinations and ensure high-quality, fact-based answers.

🧠 Architecture
The system orchestrates four specialized agents:

Orchestrator Agent: Dynamically routes queries to either a live Web Search Agent (Tavily API) or a local PDF Knowledge Agent (ChromaDB).

Analysis Agent: Extracts raw facts and reasoning from the retrieved context.

Response Agent: Drafts a professional, conversational answer based on the analysis.

Critic Agent: Fact-checks the drafted answer against the original context. If it hallucinates, it loops back to the Analysis Agent to try again.

🚀 Features
Agentic Self-Correction: Uses conditional edge routing to automatically retry failed generations.

Local Vector Storage: Uses ChromaDB and HuggingFace Embeddings for fast, local document retrieval.

Lightning Fast LLM: Powered by Groq (openai/gpt-oss-120b).

Full Observability: Integrated with LangSmith to trace agent execution, latency, and token usage.

Automated Evaluation: Includes an evaluate.py script to measure Answer Relevance and Hallucination Rates.

Streamlit UI: A clean, interactive frontend with real-time agent status updates and an Evaluation Metrics dashboard.

🛠️ Tech Stack
Orchestration: LangGraph, LangChain

LLM: Groq API

Embeddings: HuggingFace (all-MiniLM-L6-v2)

Vector DB: ChromaDB

Web Search: Tavily API

Frontend: Streamlit

Observability: LangSmith

📦 How to Run Locally
Clone the repository:

bash
git clone https://github.com/Aikaksh-Singh-Routela/multi-agent-rag.git
cd multi-agent-rag
Create a virtual environment and install dependencies:

bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
Set up your .env file with your API keys:

env
GROQ_API_KEY="your_groq_key"
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_API_KEY="your_langsmith_key"
LANGCHAIN_PROJECT="Multi-Agent-RAG"
TAVILY_API_KEY="your_tavily_key"
Run the Streamlit app:

bash
python -m streamlit run app.py
