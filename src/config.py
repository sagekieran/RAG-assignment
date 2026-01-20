"""Configuration"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MONGO_DB_URL = os.getenv("MONGO_DB_URL")

# MongoDB
DB_NAME = "company_rag"
COLLECTION_NAME = "documents"
INDEX_NAME = "vector_index"

# Models
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0

# Chunking # Going from 600 to 800 chunks resulted in a +20% precision improvement
CHUNK_SIZE = 800 # Medium size chunks for better context
CHUNK_OVERLAP = 120 # 15% of chunk size for overlap
SEPARATORS = ["\n\n", "\n", ". ", " ", ""] # Separators for chunking


# Retrieval # Going from 5 to 3 chunks resulted in no change in precision
DEFAULT_TOP_K = 3


# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "documents"

# Metadata patterns
DOC_TYPE_PATTERNS = {
    "onboarding": ["onboarding", "getting started", "new developer", "new hire", "first day", "setup guide", "welcome"],
    "api_docs": ["api", "endpoint", "authentication", "auth", "request", "response"],
    "sop": ["sop", "procedure", "workflow", "guideline", "runbook"],
    "architecture": ["architecture", "design", "infrastructure", "component"],
}

DEPARTMENT_PATTERNS = {
    "engineering": ["engineering", "developer", "code", "deploy", "git"],
    "product": ["product", "feature", "user", "roadmap"],
    "devops": ["devops", "infrastructure", "kubernetes", "docker", "aws"],
}

# Category patterns for JSON articles (auto-detection from queries)
CATEGORY_PATTERNS = {
    "leases": ["lease", "leasing", "tenant", "rent", "move-in", "move-out", "security deposit"],
    "owners": ["owner", "owner portal", "landlord", "property owner"],
    "accounting": ["accounting", "payment", "invoice", "bill", "ledger", "fee", "charge"],
    "maintenance": ["maintenance", "work order", "repair", "vendor"],
    "properties": ["property", "unit", "listing", "marketing"],
}

CODE_INDICATORS = [
    "```", "def ", "function ", "class ", "import ", "curl ",
    # React
    "useState", "useEffect", "export default", "React.", "<div", "jsx", "tsx",
    # PHP
    "<?php", "->", "::", "$_", "namespace ", "public function", "private function",
]


def validate_config():
    errors = []
    if not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY not set")
    if not MONGO_DB_URL:
        errors.append("MONGO_DB_URL not set")
    if errors:
        raise ValueError("\n".join(errors))
