import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "knowledge_base")
MODEL = "claude-sonnet-4-20250514"
MAX_AGENT_STEPS = 10
TOP_K_RESULTS = 5
