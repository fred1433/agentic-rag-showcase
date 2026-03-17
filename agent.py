"""Agentic RAG loop using Claude tool-calling.

The agent reasons about user questions, searches the knowledge base,
and iteratively refines its queries until it has enough context to answer.
"""

import json
from dataclasses import dataclass, field

import anthropic

import config
from retriever import VectorRetriever

TOOLS = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Semantic search over the indexed knowledge base. "
            "Use this to find relevant documents for answering the user's question. "
            "You can call this multiple times with different queries to refine results."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Be specific and try different phrasings.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 5, max 20).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_collection_stats",
        "description": "Returns the number of documents in the knowledge base and collection metadata.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
]

SYSTEM_PROMPT = """You are a helpful research assistant with access to a knowledge base.

Your workflow:
1. Analyze the user's question to identify what information you need.
2. Search the knowledge base using specific, targeted queries.
3. If initial results are insufficient, refine your search with different phrasings or angles.
4. Synthesize the retrieved information into a clear, accurate answer.
5. Always cite which documents informed your answer.

Be thorough but efficient. If the knowledge base doesn't contain relevant information, say so clearly rather than guessing."""


@dataclass
class AgentResult:
    answer: str
    steps: list[dict] = field(default_factory=list)
    tool_calls: int = 0


class RAGAgent:
    """Agentic RAG pipeline: Claude reasons over a knowledge base via tool-calling."""

    def __init__(
        self,
        retriever: VectorRetriever | None = None,
        model: str | None = None,
        max_steps: int | None = None,
        api_key: str | None = None,
    ):
        self._client = anthropic.Anthropic(api_key=api_key or config.ANTHROPIC_API_KEY)
        self._retriever = retriever or VectorRetriever()
        self._model = model or config.MODEL
        self._max_steps = max_steps or config.MAX_AGENT_STEPS

    def _handle_tool_call(self, tool_name: str, tool_input: dict) -> str:
        if tool_name == "search_knowledge_base":
            results = self._retriever.search(
                query=tool_input["query"],
                top_k=min(tool_input.get("top_k", 5), 20),
            )
            if not results:
                return json.dumps({"results": [], "message": "No matching documents found."})
            return json.dumps({"results": results})

        if tool_name == "get_collection_stats":
            return json.dumps(self._retriever.stats())

        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def run(self, question: str, conversation_history: list[dict] | None = None) -> AgentResult:
        """Run the agentic RAG loop. Returns answer, reasoning steps, and tool call count."""
        messages = list(conversation_history or [])
        messages.append({"role": "user", "content": question})

        result = AgentResult(answer="")

        for _ in range(self._max_steps):
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                result.answer = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                result.steps.append({"type": "answer", "content": result.answer})
                return result

            if response.stop_reason == "tool_use":
                assistant_content = response.content
                messages.append({"role": "assistant", "content": assistant_content})

                tool_results = []
                for block in assistant_content:
                    if block.type == "tool_use":
                        result.tool_calls += 1
                        tool_output = self._handle_tool_call(block.name, block.input)
                        result.steps.append({
                            "type": "tool_call",
                            "tool": block.name,
                            "input": block.input,
                            "result_preview": tool_output[:500],
                        })
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": tool_output,
                        })

                messages.append({"role": "user", "content": tool_results})
                continue

            break

        result.answer = "Agent reached maximum steps without producing a final answer."
        return result


# Convenience function for simple usage
def run(question: str, conversation_history: list[dict] | None = None) -> dict:
    agent = RAGAgent()
    result = agent.run(question, conversation_history)
    return {"answer": result.answer, "steps": result.steps, "tool_calls": result.tool_calls}
