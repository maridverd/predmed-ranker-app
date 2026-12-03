"""Camada única de acesso a LLMs. Extratores e rerankers chamam só `chat(...)`.
Para adicionar um provedor novo, inclua um ramo em get_client() e em chat()."""
import os
import re

# Variáveis de ambiente exigidas por provedor
REQUIRED_ENV = {
    "groq": ["GROQ_API_KEY"],
    "azure": ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"],
}
_clients = {}


def available(provider: str) -> bool:
    if provider == "ollama":  # servidor local precisa estar rodando
        import urllib.request
        url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1").removesuffix("/v1")
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except Exception:
            return False
    return all(os.getenv(v) for v in REQUIRED_ENV[provider])


def get_client(provider: str):
    if provider in _clients:
        return _clients[provider]
    if provider == "groq":  # API compatível com OpenAI
        from openai import OpenAI
        c = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    elif provider == "azure":
        from openai import AzureOpenAI
        c = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"))
    else:
        raise ValueError(f"Provedor desconhecido: {provider}")
    _clients[provider] = c
    return c


def azure_deployment(model: str) -> str:
    """No Azure, a chamada usa o NOME DO DEPLOYMENT, não o do modelo.
    Cada modelo pode ter o seu: AZURE_OPENAI_DEPLOYMENT_<MODELO> (ex.: gpt-4.1 -> ..._GPT_4_1).
    Sem ela, usa AZURE_OPENAI_DEPLOYMENT (só serve se houver um único modelo Azure)."""
    per_model = "AZURE_OPENAI_DEPLOYMENT_" + re.sub(r"\W", "_", model).upper()
    return os.getenv(per_model) or os.environ["AZURE_OPENAI_DEPLOYMENT"]


def chat(provider: str, model: str, prompt: str, max_tokens: int = 400) -> str:
    c = get_client(provider)
    if provider == "azure":
        model = azure_deployment(model)
    r = c.chat.completions.create(model=model, max_tokens=max_tokens, temperature=0,
                                  messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content or ""


def embed(provider: str, texts: list[str]) -> list[list[float]]:
    """Embeddings via Azure OpenAI. O deployment vem de AZURE_OPENAI_EMBEDDING_DEPLOYMENT."""
    if provider != "azure":
        raise ValueError("embed() só implementado para 'azure'")
    c = get_client(provider)
    dep = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    out = []
    for i in range(0, len(texts), 100):  # lotes de 100
        out += [d.embedding for d in c.embeddings.create(model=dep, input=texts[i:i + 100]).data]
    return out