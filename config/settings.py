from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    langsmith_api_key: str = ""
    langsmith_project: str = "deepsearch-agent"
    langchain_tracing_v2: bool = True

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "papers"

    neo4j_url: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    arxiv_max_results: int = 5
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_retrieval: int = 10
    top_k_rerank: int = 3

    planner_model: str = "gpt-4o-mini"
    worker_model: str = "gpt-4o-mini"

    model_config = {"env_file": ".env", "protected_namespaces": ()}


settings = Settings()
