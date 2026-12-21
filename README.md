# Hybrid RAG API

[![CI](https://github.com/cauang/hybrid-rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/cauang/hybrid-rag-api/actions/workflows/ci.yml)

API em FastAPI que responde perguntas sobre uma base de documentos Markdown/TXT e cita as fontes. A busca funde BM25 com similaridade de cosseno por Reciprocal Rank Fusion (RRF), e um filtro de relevância recusa perguntas sem apoio nos documentos.

Roda offline e sem chave de API: o padrão usa TF-IDF e devolve os trechos encontrados. Embeddings densos e geração de texto são opcionais, via Ollama ou qualquer API compatível com a da OpenAI.

## Arquitetura

```mermaid
flowchart LR
    C[Cliente] -->|POST /api/v1/chat| S[Sanitização e intenção]
    S --> K{Cache?}
    K -->|não| B[BM25]
    K -->|não| V[Cosseno: TF-IDF ou embeddings]
    B --> F[RRF]
    V --> F
    F --> G{Relevante?}
    G -->|sim| L[LLM ou trechos literais]
    G -->|não| R[Recusa]
    D[DOCS_DIR] --> I[Seções e chunks] --> B & V
```

| Caminho | Responsabilidade |
|---|---|
| `src/ingestion` | Leitura dos arquivos, divisão por seção e chunking |
| `src/services/retrieval` | BM25, TF-IDF, embeddings, fusão e filtro de relevância |
| `src/services/llm` | Provedores de LLM e montagem do prompt |
| `src/services/conversation` | Cache com TTL e memória por sessão |
| `src/services/rag_pipeline.py` | Orquestração |
| `evaluation` | Perguntas rotuladas e script de métricas |

## Como rodar

Requer Python 3.11 ou superior.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.main:app --reload
```

Ou com Docker (Compose 2.24+): `docker compose up --build`. A documentação interativa fica em `http://127.0.0.1:8000/docs`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Como fazer rollback de um deploy?", "session_id": "demo-1"}'

curl "http://127.0.0.1:8000/api/v1/search?q=erro+429+limite&top_k=3"
```

| Endpoint | Função |
|---|---|
| `POST /api/v1/chat` | Responde com fontes. `session_id` é opcional e ativa a memória |
| `GET /api/v1/search` | Retorna os trechos e os scores, sem filtro de relevância nem LLM |
| `POST /api/v1/ingest` | Refaz o índice a partir de `DOCS_DIR` ou de uma pasta dentro dele |
| `GET /health` | Estado, tamanho do índice, LLM configurado e backend vetorial em uso |

### Com Ollama

```bash
ollama pull llama3.2:3b   # geração
ollama pull bge-m3        # embeddings multilíngues
cp .env.example .env      # ajuste LLM_PROVIDER=ollama e EMBEDDING_PROVIDER=ollama
```

Se o LLM falhar, a resposta traz os trechos literais e `provider` indica `extractive_fallback`. Se os embeddings falharem, a busca usa TF-IDF, e o campo `vector_backend` de cada fonte mostra qual backend gerou o score. Se o Ollama estava fora do ar durante a indexação, chame `/api/v1/ingest` quando ele voltar.

## Configuração

Variáveis de ambiente ou arquivo `.env`. A lista completa está em [`.env.example`](.env.example).

| Variável | Padrão | Descrição |
|---|---|---|
| `DOCS_DIR` | `sample_docs` | Raiz dos documentos e limite do que `/ingest` pode ler |
| `INGEST_API_KEY` | vazio | Se definida, `/ingest` exige o header `X-API-Key` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | Tamanho e sobreposição dos chunks, em caracteres |
| `TOP_K` | `4` | Trechos recuperados por pergunta |
| `EMBEDDING_PROVIDER` | `tfidf` | `tfidf` (esparso, offline) ou `ollama` (denso) |
| `OLLAMA_EMBEDDING_MODEL` | `bge-m3` | Modelo usado em `/api/embed` |
| `MIN_RELEVANCE_SCORE` | `0.10` | Cosseno mínimo do filtro com TF-IDF |
| `MIN_DENSE_RELEVANCE_SCORE` | `0.5` | Cosseno mínimo com embeddings densos. Valor não calibrado |
| `LLM_PROVIDER` | `extractive` | `extractive`, `ollama` ou `openai` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | Servidor e modelo do Ollama |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | API da OpenAI / vazio / `gpt-4o-mini` | Qualquer API compatível |
| `MEMORY_MAX_TURNS` / `MEMORY_MAX_SESSIONS` | `6` / `1000` | Limites da memória de conversa |
| `CACHE_TTL_SECONDS` / `CACHE_MAX_ITEMS` | `300` / `256` | Limites do cache de respostas |

No Compose, `DOCS_DIR` e o endereço do Ollama são definidos no próprio `docker-compose.yml`. Para trocar o segundo, use `DOCKER_OLLAMA_BASE_URL`.

## Avaliação

`python -m evaluation.run` mede a busca em 28 perguntas rotuladas sobre `sample_docs` (11 chunks): 10 diretas, 10 paráfrases com vocabulário diferente do texto e 8 fora do escopo.

| Método | Perguntas | Recall@1 | Recall@3 | MRR |
|---|---|---|---|---|
| BM25 | diretas | 0,95 | 1,00 | 1,00 |
| BM25 | paráfrases | 0,30 | 0,50 | 0,38 |
| TF-IDF | diretas | 0,95 | 1,00 | 1,00 |
| TF-IDF | paráfrases | 0,30 | 0,50 | 0,38 |
| Híbrido (RRF) | diretas | 0,95 | 1,00 | 1,00 |
| Híbrido (RRF) | paráfrases | 0,30 | 0,50 | 0,38 |

**A fusão não trouxe ganho aqui.** BM25 e TF-IDF usam os mesmos termos e erram nas mesmas perguntas, então fundir os dois não acrescenta informação. O RRF passa a fazer sentido quando o segundo ranking é denso. Essa configuração está implementada e testada com respostas simuladas, mas **ainda não foi medida** com um modelo real (`python -m evaluation.run --embeddings ollama`).

Filtro de relevância, com o limiar padrão em negrito:

| Critério de aceite | Diretas aceitas | Paráfrases aceitas | Fora do escopo recusadas |
|---|---|---|---|
| Só BM25 (algum termo em comum) | 10/10 | 7/10 | 2/8 |
| Cosseno ≥ 0,05 | 10/10 | 5/10 | 3/8 |
| **Cosseno ≥ 0,10** | **10/10** | **0/10** | **6/8** |
| Cosseno ≥ 0,15 | 10/10 | 0/10 | 8/8 |

TF-IDF e híbrido compartilham o mesmo filtro. Com sinal apenas lexical, paráfrases e perguntas fora do escopo recebem scores parecidos, e nenhum limiar separa bem as duas. O padrão prefere recusar a responder com o trecho errado; reduza `MIN_RELEVANCE_SCORE` para aceitar mais perguntas.

O conjunto é pequeno e foi escrito pelo mesmo autor do projeto: serve para comparar configurações e detectar regressões, não para estimar qualidade em produção. O filtro também foi revisado depois de uma primeira medição nessas perguntas, portanto seus números não são um teste cego.

## Decisões e limitações

- **RRF ordena, não mede relevância.** O score só depende da posição: o primeiro resultado de uma pergunta absurda pontua como o de uma pergunta perfeita. Por isso o filtro usa o cosseno, e `hybrid_score` não deve ser lido como confiança.
- **O filtro de prompt injection é uma heurística.** São expressões regulares que barram frases conhecidas em português e inglês. Reformular a frase basta para passar, e o conteúdo dos documentos não é verificado. Não trate como barreira de segurança.
- **`/ingest` só lê dentro de `DOCS_DIR`.** Links simbólicos e `..` são resolvidos antes da checagem. A chave é opcional e vem desligada; defina `INGEST_API_KEY` antes de expor a API.
- **Não há autenticação nos demais endpoints.** Quem souber um `session_id` continua aquela conversa.
- **Tudo fica em memória, em um único processo.** Índice, cache e sessões se perdem ao reiniciar e não são compartilhados entre workers. A busca percorre todos os chunks, o que atende bases pequenas.
- **A busca usa só a pergunta atual.** O histórico vai para o LLM, mas "e no plano Starter?" não é reescrita com o contexto anterior.
- **Sem stemming.** "projeto" e "projetos" são termos diferentes para BM25 e TF-IDF.

## Desenvolvimento

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && mypy
pytest --cov
```

## Licença

[MIT](LICENSE)
