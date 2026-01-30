# Budget RAG Shared

Shared Python package containing common modules used by:
- `budget-rag-ingestion` (Fargate PDF processing service)
- `budget-rag-chatbot-agent` (Fargate agent service)

## Modules

- **database**: PostgreSQL connection management, chunk CRUD operations
- **embedding**: OpenAI embedding generation with batch processing
- **config**: Shared configuration and environment variable management

## Installation

```bash
# Install from private GitHub repository
pip install git+https://${GITHUB_TOKEN}@github.com/yourorg/budget-rag-shared.git@v1.0.0
```

## Development

```bash
# Install in editable mode for local development
pip install -e .
```

## Versioning

Uses semantic versioning. Release tags:
- `v1.0.0` - Initial release with database, embedding modules
- Future releases: `v1.1.0`, `v1.2.0`, etc.

## Environment Variables

Required environment variables (managed by consuming services):
- `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`
- `OPENAI_API_KEY`

## Usage

```python
from budget_rag_shared.database import create_connection, insert_chunks_batch
from budget_rag_shared.embedding import generate_embeddings_for_chunks

# Create database connection
conn = create_connection()

# Generate embeddings
chunks_with_embeddings = generate_embeddings_for_chunks(chunks)

# Insert into database
insert_chunks_batch(conn, chunks_with_embeddings)
```
