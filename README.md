# Hybrid RAG API

API REST em Python e FastAPI para busca e resposta baseada em documentacao (RAG), combinando recuperacao hibrida (BM25 + similaridade vetorial TF-IDF com Reciprocal Rank Fusion), sanitizacao contra prompt injection, memoria de conversa por sessao, cache TTL e provedor de LLM plugavel.

## Arquitetura

```mermaid
flowchart LR
    U[Cliente HTTP] --> API[FastAPI /api/v1/chat]
    API --> SAN[Sanitizador de Seguranca]
    SAN --> INT[Classificador de Intencao]
    INT --> CACHE[Cache TTL]
    CACHE --> RET[Busca Hibrida BM25 + TF-IDF RRF]
    RET --> REL[Avaliador de Relevancia]
    REL --> LLM[Provedor LLM: Ollama / OpenAI / Extractive]
    LLM --> MEM[Memoria de Sessao]
    DOCS[sample_docs Markdown/TXT] --> ING[Chunker por Secao]
    ING --> RET
```

## O que esta implementado

- **Ingestao por secao:** le arquivos `.md` e `.txt` de `DOCS_DIR`, preservando titulos de secao e aplicando chunking com sobreposicao.
- **Busca hibrida (BM25 + vetorial + RRF):** combina correspondencia lexical exata (BM25) com similaridade de cosseno TF-IDF, fundindo os rankings via Reciprocal Rank Fusion.
- **Filtro de relevancia:** evita respostas inventadas quando a pergunta esta fora do escopo da base indexada.
- **Guardrails de entrada:** remove caracteres de controle, limita tamanho da consulta e bloqueia padroes comuns de prompt injection em portugues e ingles.
- **Memoria e cache:** mantem historico limitado por `session_id` e cache LRU com TTL para consultas repetidas sem sessao.
- **LLM plugavel:** funciona pronto para teste local sem chave externa (`LLM_PROVIDER=extractive`), com **Ollama** local (`LLM_PROVIDER=ollama`) ou qualquer API compativel com **OpenAI** (`LLM_PROVIDER=openai`), com fallback automatico caso o provedor fique indisponivel.

## Como rodar localmente

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn src.main:app --reload
```

A documentacao interativa (Swagger) fica em `http://127.0.0.1:8000/docs`.

### Rodando com Docker

```bash
docker compose up --build
```

### Usando com Ollama local

1. Instale o [Ollama](https://ollama.com) e baixe um modelo:
   ```bash
   ollama pull llama3.2:3b
   ```
2. Copie `.env.example` para `.env` e ajuste:
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=llama3.2:3b
   ```

## Exemplos de uso

**Perguntar no chat:**

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Como fazer rollback de um deploy?", "session_id": "demo-1"}'
```

**Buscar trechos direto no indice hibrido:**

```bash
curl "http://127.0.0.1:8000/api/v1/search?q=erro+429+limite&top_k=3"
```

**Reindexar documentos:**

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest
```

## Testes e Lint

```bash
ruff check src tests
pytest -v
```
