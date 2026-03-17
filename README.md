# Agentic RAG with Claude Tool-Calling

An AI agent that **reasons over a knowledge base** using Claude's native tool-calling and ChromaDB vector search.

Unlike traditional RAG (retrieve → generate), this agent **decides when to search, what to search for, and whether results are sufficient** before answering. It reformulates queries, cross-references results, and identifies gaps — the same way a human researcher would.

## Architecture

```
User Question
     │
     ▼
┌─────────────┐     ┌──────────────────┐
│  FastAPI     │────▶│  Agent Loop      │
│  /query      │     │  (Claude API)    │
└─────────────┘     └───────┬──────────┘
                            │ tool_use
                    ┌───────▼──────────┐
                    │ search_knowledge  │◀─── Reformulate
                    │ _base            │───▶ & retry if
                    │ (ChromaDB)       │     insufficient
                    └──────────────────┘
                            │
                    ┌───────▼──────────┐
                    │  Final Answer    │
                    │  with citations  │
                    └──────────────────┘
```

## Key Design Decisions

**Why agentic, not single-pass RAG?**
Single-pass RAG fails on complex questions that require information from multiple angles. The agent loop lets Claude decide _how many_ searches to run and _what_ to search for based on intermediate results.

**Why Claude tool-calling, not LangChain?**
Claude's native tool-calling is deterministic and type-safe. No framework abstraction layer, no hidden prompt engineering — just the Anthropic SDK and JSON Schema tool definitions. Easier to debug, easier to extend.

**Why ChromaDB?**
Zero-config vector search with built-in sentence-transformer embeddings. Runs embedded in the same process — no external services, no API keys for search. Swap it for Pinecone/Weaviate/Qdrant in production by changing `retriever.py`.

## Quick Start

```bash
# Clone and configure
git clone https://github.com/fred1433/agentic-rag-showcase.git
cd agentic-rag-showcase
cp .env.example .env  # Add your ANTHROPIC_API_KEY

# Install dependencies
pip install -r requirements.txt

# Ingest sample data
python ingest.py sample_data.json

# Run the server
uvicorn main:app --reload
```

## Usage

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does agentic RAG differ from traditional RAG?"}'
```

Response:

```json
{
  "answer": "Agentic RAG extends traditional RAG by giving the LLM agency over the retrieval process...",
  "steps": [
    {"type": "tool_call", "tool": "search_knowledge_base", "input": {"query": "agentic RAG vs traditional RAG"}},
    {"type": "tool_call", "tool": "search_knowledge_base", "input": {"query": "RAG retrieve generate pipeline"}},
    {"type": "answer", "content": "..."}
  ],
  "tool_calls": 2
}
```

The `steps` array shows the agent's reasoning chain — useful for debugging and observability.

### Ingest your own documents

```bash
# From files (Markdown, text, JSON)
python ingest.py docs/*.md papers/*.txt

# Via API
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"documents": [{"id": "doc1", "text": "Your content here", "metadata": {"source": "manual"}}]}'
```

### Docker

```bash
docker compose up --build
# API available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

## Project Structure

```
├── main.py          # FastAPI endpoints (/query, /ingest, /stats, /health)
├── agent.py         # Agentic loop: Claude tool-calling with iterative search
├── retriever.py     # ChromaDB vector search and document management
├── ingest.py        # CLI for document ingestion with automatic chunking
├── config.py        # Environment-based configuration
├── sample_data.json # Sample knowledge base (AI/RAG concepts)
├── Dockerfile
└── docker-compose.yml
```

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/query` | POST | Ask the agent a question. Returns answer + reasoning steps. |
| `/ingest` | POST | Add documents to the knowledge base. |
| `/stats` | GET | Knowledge base document count. |
| `/health` | GET | Health check. |
| `/docs` | GET | Interactive OpenAPI documentation (Swagger UI). |

## Extending

**Add a new tool** — Define it in `TOOLS` (agent.py) with a JSON Schema, add the handler in `_handle_tool_call`. The agent will use it when relevant.

**Swap the vector store** — Replace `retriever.py`. The agent only calls `retriever.search()` and `retriever.collection_stats()` — two functions.

**Add authentication** — FastAPI middleware or dependency injection. The `/query` endpoint is the only one that calls Claude.

## License

MIT
