# Database configuration
DB_CONFIG = {
    "server": "127.0.0.1",
    "port": 1433,
    "user": "sa",
    "password": "YourStrongP@ssw0rd123!",
    "database": "StandardAMS_SPIT3",
}

# LLM configuration (NVIDIA NIM API - OpenAI compatible)
LLM_CONFIG = {
    "base_url": "https://integrate.api.nvidia.com/v1",
    "api_key": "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",
    "model": "openai/gpt-oss-120b",
}

# Output directory for CSV files
OUTPUT_DIR = "output"
