# Building Conversational Q&A Chatbot with Message History

This repository contains a Jupyter notebook (conversationQandA.ipynb) that demonstrates how to build a retrieval-augmented, conversation-aware question-answering chatbot with message history using LangChain-style components.

## Summary

The notebook walks through the end-to-end process of creating a conversational QA system that:

- Loads and preprocesses web content as documents.
- Creates embeddings (Hugging Face) and a vector store (Chroma).
- Builds a Retriever-Augmented Generation (RAG) pipeline using a chat LLM (Groq's ChatGroq in the notebook).
- Adds chat history awareness so the system can reformulate follow-up questions into standalone queries and maintain conversational context.
- Demonstrates a runnable conversational chain that persists session-based message history for multi-turn interactions.

Files

- conversationQandA.ipynb — The main notebook showing the full implementation and examples.
- README.md — This file.

## Key Components (as implemented in the notebook)

1. Environment & LLM
   - Loads environment variables (e.g., GROQ_API_KEY, HF_TOKEN) via dotenv.
   - Uses ChatGroq as the LLM (example in notebook uses model `qwen/qwen3.6-27b`).

2. Embeddings & Vector Store
   - Sets `HF_TOKEN` and creates embeddings using `HuggingFaceEmbeddings` (model: `all-MiniLM-L6-v2`).
   - Uses Chroma as the vector store and converts web-scraped content into retrievable chunks.

3. Document Loading & Chunking
   - Uses `WebBaseLoader` with BeautifulSoup filters to scrape a blog post (example: Lilian Weng's agent post).
   - Splits documents with `RecursiveCharacterTextSplitter` (chunk_size=1000, chunk_overlap=200).

4. Retriever & RAG Chain
   - Builds a retriever from Chroma and a QA prompt template (system prompt + human input).
   - Creates a RAG pipeline using a `create_retrieval_chain` that combines the retriever with an answer-generation chain.

5. Chat History / Contextualization
   - Adds a contextualization step that reformulates follow-up questions into standalone queries using a system prompt and `MessagesPlaceholder`.
   - Wraps the retriever into a history-aware retriever using `create_history_aware_retriever` so retrieved context can take past messages into account.
   - Demonstrates usage of `RunnableWithMessageHistory` (noting a deprecation warning in the notebook) to persist session history in a simple in-memory store.

6. Example Interaction
   - Example questions in the notebook:
     - "What is Self-Reflection?"
     - "Tell me more about it"
     - Multi-turn interactions are shown using `session_id` to keep history.

## How to run

1. Clone the repository:

   git clone https://github.com/anuj-kumar-04/Building-Conversational-Q-A-Chatbot-with-Message-History.git
   cd Building-Conversational-Q-A-Chatbot-with-Message-History

2. Create a virtual environment and install dependencies (adjust as needed):

   python -m venv .venv
   source .venv/bin/activate  # macOS / Linux
   .\.venv\Scripts\activate   # Windows (PowerShell)

   pip install -r requirements.txt

   If a requirements file is not present, install the main packages used in the notebook:

   pip install python-dotenv bs4 langchain-classic langchain-core langchain-chroma langchain-huggingface langchain-community langchain-text-splitters chromadb

   Note: package names and versions in the notebook may vary; use the versions compatible with your environment.

3. Set required environment variables (example):

   - GROQ_API_KEY — API key for Groq (ChatGroq client used in notebook)
   - HF_TOKEN — Hugging Face token if required for embeddings/models

   Create a `.env` file in the repo root or export environment variables in your shell.

4. Open the notebook:

   jupyter notebook conversationQandA.ipynb

   Walk through each cell and execute them in order.

## Notes & Tips

- The notebook shows certain methods and classes from `langchain-classic` and related packages. APIs may change; consult package docs if you see deprecation warnings.
- The notebook stores chat history in a simple in-memory store for demonstration. For production, replace it with a persistent store (Redis, a database, or LangChain-supported message stores).
- The example uses web scraping (WebBaseLoader). Respect website robots.txt and scraping policies.
- If you are not using Groq or the `qwen` model, swap in your preferred LLM client and model.

## License

Specify your license here (e.g., MIT) or add a LICENSE file to the repository.

## Acknowledgments

This notebook references blog content such as Lilian Weng's post about autonomous agents as an example document source for retrieval and illustration.
