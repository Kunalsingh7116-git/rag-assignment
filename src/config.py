# src/config.py
"""
Configuration loader for RAG application.
Validates YAML config files and provides typed access to all parameters.
"""

import os
from pathlib import Path
from typing import Optional, Dict, List, Any
from pydantic import BaseModel, Field, validator
import yaml
import dotenv

# Load .env file
dotenv.load_dotenv()


class LLMConfig(BaseModel):
    type: str  # "anthropic", "gemini", etc.
    model: str
    api_key: Optional[str] = None
    max_tokens: int = 500
    temperature: float = 0.7
    
    def __init__(self, **data):
        # Resolve ${VAR_NAME} references
        for key, value in data.items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                data[key] = os.getenv(env_var, value)
        super().__init__(**data)


class LLMProviderConfig(BaseModel):
    generator: LLMConfig
    judge: LLMConfig


class EmbeddingConfig(BaseModel):
    model: str
    dimensions: int
    type: str = "local"  # "local" or "api"
    batch_size: int = 32


class ChunkingConfig(BaseModel):
    chunk_size: int
    chunk_overlap: int
    min_chunk_size: int = 50
    separator: str = "\n\n"


class VectorStoreSchemaField(BaseModel):
    name: str = ""
    type: str = "string"


class VectorStoreConfig(BaseModel):
    type: str = "lancedb"  # "lancedb", "chroma", "qdrant"
    path: str
    table_name: str = "chunks"
    
    class Schema(BaseModel):
        vector_field: str = "vector"
        text_field: str = "text"
        metadata_fields: List[str] = []
    
    schema: Schema = Field(default_factory=Schema)


class RerankerConfig(BaseModel):
    enabled: bool = False
    model: str = ""
    type: str = "local"
    top_k_final: int = 5
    batch_size: int = 32


class RetrievalConfig(BaseModel):
    top_k_dense: int = 50
    metric: str = "cosine"
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    top_k: int = 5


class JudgeRubricCriterion(BaseModel):
    description: str
    scale: List[int] = [1, 2, 3, 4, 5]
    anchors: Dict[int, str] = {}
    weight: float = 1.0


class JudgeConfig(BaseModel):
    model: str
    num_runs: int = 1
    require_agreement: Optional[bool] = None
    agreement_threshold: Optional[float] = None
    position_bias_audit: bool = False
    swap_order: bool = False
    flip_rate_threshold: Optional[float] = None
    confidence_probe: bool = False
    verbose_probe: bool = False
    
    rubric: Dict[str, JudgeRubricCriterion] = {}


class MetricsConfig(BaseModel):
    retrieval: List[str] = []
    answer: List[str] = []


class EvaluationConfig(BaseModel):
    test_cases_path: str
    num_test_cases: int = 20
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    track_latency: bool = True
    latency_percentiles: List[int] = [50, 95]
    judge: JudgeConfig = Field(default_factory=JudgeConfig)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "json"
    log_file: str = "logs/app.jsonl"
    track: List[str] = []
    log_prompts: bool = True
    log_responses: bool = True


class CostTrackingConfig(BaseModel):
    enabled: bool = True
    output_file: str = "logs/costs.jsonl"
    track_by: List[str] = []
    
    # Optional pricing
    pricing: Optional[Dict[str, Dict[str, float]]] = None
    max_budget_usd: Optional[float] = None


class CachingConfig(BaseModel):
    embeddings: bool = True
    retrievals: bool = False
    judgments: bool = False
    cache_dir: str = ".cache"
    ttl_hours: int = 24


class ExperimentVariant(BaseModel):
    name: str
    retrieval: Optional[Dict[str, Any]] = None
    chunking: Optional[Dict[str, Any]] = None


class ExperimentsConfig(BaseModel):
    variants: List[ExperimentVariant] = []


class PerformanceConfig(BaseModel):
    max_workers: int = 4
    batch_size: int = 32
    timeout_seconds: int = 30
    max_retries: int = 1


class IngestionPdfConfig(BaseModel):
    use_ocr: bool = False
    extract_tables: bool = False
    preserve_formatting: bool = False


class IngestionConfig(BaseModel):
    supported_formats: List[str] = ["pdf", "md", "html"]
    force_reingest: bool = False
    pdf: IngestionPdfConfig = Field(default_factory=IngestionPdfConfig)


class QAConfig(BaseModel):
    validate_chunk_schema: bool = True
    validate_metadata: bool = True
    spot_check_rate: float = 0.1


class BiasAuditConfig(BaseModel):
    enabled: bool = False
    output_file: str = "logs/bias_audit.jsonl"
    checks: List[str] = []


class ResultsConfig(BaseModel):
    format: str = "json"
    output_file: str = "eval/results.json"
    include_per_query: bool = True
    include_summary: bool = True


class RAGConfig(BaseModel):
    """Root configuration object"""
    
    llm_provider: LLMProviderConfig
    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    cost_tracking: CostTrackingConfig = Field(default_factory=CostTrackingConfig)
    caching: CachingConfig = Field(default_factory=CachingConfig)
    experiments: ExperimentsConfig = Field(default_factory=ExperimentsConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    bias_audit: BiasAuditConfig = Field(default_factory=BiasAuditConfig)
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    
    # Computed properties
    is_dev_mode: bool = False
    config_path: str = ""
    
    class Config:
        arbitrary_types_allowed = True
    
    @validator("llm_provider", pre=True, always=True)
    def validate_llm_provider(cls, v):
        if isinstance(v, dict):
            return LLMProviderConfig(**v)
        return v


def load_config(env: str = None) -> RAGConfig:
    """
    Load configuration from YAML file.
    
    Args:
        env: "dev" or "prod". If None, uses DEV_MODE env variable.
    
    Returns:
        RAGConfig: Validated configuration object
    
    Example:
        config = load_config("dev")
        llm = get_llm_provider(config)
        db = lancedb.connect(config.vector_store.path)
    """
    
    # Determine environment
    if env is None:
        env = "dev" if os.getenv("DEV_MODE", "true").lower() == "true" else "prod"
    
    # Load YAML
    config_path = Path(__file__).parent.parent / "config" / f"{env}.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Validate and create
    config = RAGConfig(**config_dict)
    config.is_dev_mode = (env == "dev")
    config.config_path = str(config_path)
    
    return config


def get_llm_provider(config: RAGConfig):
    """Factory function to get appropriate LLM provider"""
    
    from anthropic import Anthropic
    try:
        import google.generativeai as genai
    except ImportError:
        genai = None
    
    provider_type = config.llm_provider.generator.type.lower()
    
    if provider_type == "anthropic":
        return AnthropicProvider(config.llm_provider.generator)
    elif provider_type == "gemini":
        if genai is None:
            raise ImportError("google-generativeai not installed. pip install google-generativeai")
        return GeminiProvider(config.llm_provider.generator)
    else:
        raise ValueError(f"Unknown LLM provider: {provider_type}")


class AnthropicProvider:
    """Claude LLM Provider"""
    
    def __init__(self, config: LLMConfig):
        from anthropic import Anthropic
        self.config = config
        self.client = Anthropic(api_key=config.api_key)
        self.last_usage = None
    
    def generate(self, prompt: str, max_tokens: int = None) -> str:
        """Generate text response"""
        max_tokens = max_tokens or self.config.max_tokens
        
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=max_tokens,
            temperature=self.config.temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        
        self.last_usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "model": self.config.model,
            "provider": "anthropic"
        }
        
        return response.content[0].text
    
    def get_usage(self) -> Dict[str, int]:
        """Get token usage from last call"""
        return self.last_usage or {}


class GeminiProvider:
    """Gemini LLM Provider"""
    
    def __init__(self, config: LLMConfig):
        import google.generativeai as genai
        self.config = config
        genai.configure(api_key=config.api_key)
        self.client = genai.GenerativeModel(config.model)
        self.last_usage = None
    
    def generate(self, prompt: str, max_tokens: int = None) -> str:
        """Generate text response"""
        max_tokens = max_tokens or self.config.max_tokens
        
        response = self.client.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": self.config.temperature
            }
        )
        
        self.last_usage = {
            "input_tokens": response.usage_metadata.prompt_token_count,
            "output_tokens": response.usage_metadata.candidates_token_count,
            "model": self.config.model,
            "provider": "gemini"
        }
        
        return response.text
    
    def get_usage(self) -> Dict[str, int]:
        """Get token usage from last call"""
        return self.last_usage or {}


# Global config instance
_config: Optional[RAGConfig] = None


def get_config() -> RAGConfig:
    """Get or load global config"""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: RAGConfig):
    """Set global config"""
    global _config
    _config = config


if __name__ == "__main__":
    # Test loading both configs
    print("=== DEV CONFIG ===")
    dev_config = load_config("dev")
    print(f"LLM Provider: {dev_config.llm_provider.generator.type}")
    print(f"Model: {dev_config.llm_provider.generator.model}")
    print(f"Vector Store: {dev_config.vector_store.path}")
    print(f"Reranker Enabled: {dev_config.retrieval.reranker.enabled}")
    
    print("\n=== PROD CONFIG ===")
    prod_config = load_config("prod")
    print(f"LLM Provider: {prod_config.llm_provider.generator.type}")
    print(f"Model: {prod_config.llm_provider.generator.model}")
    print(f"Vector Store: {prod_config.vector_store.path}")
    print(f"Reranker Enabled: {prod_config.retrieval.reranker.enabled}")
    print(f"Test Cases: {prod_config.evaluation.num_test_cases}")
