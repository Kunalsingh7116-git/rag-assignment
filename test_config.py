from src.config import load_config

config = load_config("dev")

print(config.llm_provider.generator.model)