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

Ou com Docker (Compose 2.24+): `docker compose up --build`. Para indexar uma pasta sua em vez dos exemplos, informe o caminho dela; o container a lê em modo somente leitura:

```bash
DOCKER_DOCS_DIR=/caminho/dos/docs docker compose up --build
```

A documentação interativa fica em `http://127.0.0.1:8000/docs`.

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
| `POST /api/v1/ingest` | Refaz o índice a partir de `DOCS_DIR` ou de uma pasta dentro dele. Sem nada para indexar, responde 409 e mantém o índice atual |
| `GET /health` | Estado, tamanho do índice, LLM configurado e backend vetorial em uso |

### Com Ollama

```bash
ollama pull llama3.2:3b   # geração
ollama pull bge-m3        # embeddings multilíngues
cp .env.example .env      # ajuste LLM_PROVIDER=ollama e EMBEDDING_PROVIDER=ollama
```

Se o LLM falhar, a resposta traz os trechos literais e `provider` indica `extractive_fallback`. Se os embeddings falharem, a busca usa TF-IDF, e o campo `vector_backend` de cada fonte mostra qual backend gerou o score. Uma resposta afetada por uma falha momentânea dessas não vai para o cache. Se o Ollama estava fora do ar durante a indexação, chame `/api/v1/ingest` quando ele voltar.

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
| `MIN_TERM_COVERAGE` | `0.45` | Fração mínima dos termos da pergunta, ponderada por IDF, que o trecho precisa conter |
| `MIN_DENSE_RELEVANCE_SCORE` | `0.5` | Com embeddings densos, cosseno que também basta para aceitar o trecho. Valor não calibrado |
| `LLM_PROVIDER` | `extractive` | `extractive`, `ollama` ou `openai` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | Servidor e modelo do Ollama |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | API da OpenAI / vazio / `gpt-4o-mini` | Qualquer API compatível. Sem chave, a aplicação só inicia se a URL não for a da OpenAI |
| `MEMORY_MAX_TURNS` / `MEMORY_MAX_SESSIONS` | `6` / `1000` | Trocas (pergunta e resposta) guardadas por sessão e enviadas ao LLM, e número de sessões. `0` trocas desliga a memória |
| `CACHE_TTL_SECONDS` / `CACHE_MAX_ITEMS` | `300` / `256` | Limites do cache de respostas |

No Compose, `DOCS_DIR` e o endereço do Ollama são definidos no próprio `docker-compose.yml`. Para trocá-los, use `DOCKER_DOCS_DIR` (a pasta na sua máquina, que o usuário do container precisa poder ler) e `DOCKER_OLLAMA_BASE_URL`, no `.env` ou no terminal.

`MIN_TERM_COVERAGE` substitui `MIN_RELEVANCE_SCORE`, que agora é ignorada: as escalas são diferentes, então não reaproveite o valor antigo.

## Avaliação

`python -m evaluation.run` mede a busca em 145 perguntas rotuladas sobre `sample_docs` (11 chunks), em dois grupos:

- **Ajuste (115):** orientam mudanças no código e nos limiares. São 10 diretas, 10 paráfrases com vocabulário diferente do texto, 58 do dia a dia ("Quanto custa o plano Pro?", "Olá, bom dia! Como faço..."), 13 fora do escopo e 24 de domínio próximo, que falam de planos, deploy ou suporte mas não têm resposta nos documentos.
- **Reservadas (30):** 20 do dia a dia, 8 de domínio próximo e 2 fora do escopo. Não orientam mudanças e são medidas só no limiar padrão.

"Antes" é a versão sem stemming, sem títulos no índice e com filtro pelo cosseno do TF-IDF (≥ 0,10), medida nas mesmas perguntas.

### Filtro de relevância

"Certas" são as perguntas aceitas que trazem a seção correta entre as fontes.

| Perguntas | Aceitas, antes → depois | Certas, antes → depois |
|---|---|---|
| Ajuste, diretas (10) | 10 → 10 | 10 → 10 |
| Ajuste, paráfrases (10) | 0 → 1 | 0 → 0 |
| Ajuste, dia a dia (58) | 37 → 41 | 30 → 39 |
| **Reservadas, dia a dia (20)** | **13 → 13** | **12 → 13** |

| Perguntas | Recusadas, antes → depois |
|---|---|
| Ajuste, fora do escopo (13) | 11 → 13 |
| Ajuste, domínio próximo (24) | 21 → 24 |
| **Reservadas, fora do escopo (2)** | **1 → 2** |
| **Reservadas, domínio próximo (8)** | **6 → 7** |

**O ganho nas perguntas reservadas é pequeno.** Quase toda a melhora aparece nas perguntas usadas no ajuste. Dois lotes reservados anteriores chegaram a piorar em seções certas, de 10 para 8 em 16 e de 11 para 9 em 20, com as recusas já completas nas duas versões. Eles passaram para o grupo de ajuste e foram substituídos por perguntas novas. As seis últimas perguntas de ajuste ("Como funciona o rollback?", "Quanto tempo demora o build?"...) foram escritas a partir de falhas já conhecidas, então o acerto nelas mostra a correção, não a qualidade geral. Conte com cerca de um terço das perguntas comuns recusadas mesmo havendo resposta.

O limiar troca uma coisa pela outra (perguntas de ajuste, padrão em negrito):

| Cobertura mínima | Dia a dia: aceitas / certas (58) | Fora do escopo recusadas (13) | Domínio próximo recusadas (24) |
|---|---|---|---|
| Algum termo em comum | 58 / 56 | 4 | 2 |
| 0,30 | 52 / 46 | 11 | 17 |
| 0,40 | 44 / 40 | 12 | 24 |
| **0,45** | **41 / 39** | **13** | **24** |
| 0,50 | 37 / 35 | 13 | 24 |
| 0,60 | 25 / 23 | 13 | 24 |

O padrão prefere recusar a responder com o trecho errado; reduza `MIN_TERM_COVERAGE` para aceitar mais perguntas.

### Ordenação

| Método | Perguntas | Recall@1 | Recall@3 | MRR |
|---|---|---|---|---|
| Híbrido, antes | ajuste, diretas | 0,95 | 1,00 | 1,00 |
| Híbrido, antes | ajuste, paráfrases | 0,30 | 0,50 | 0,38 |
| Híbrido, antes | ajuste, dia a dia | 0,73 | 0,90 | 0,82 |
| Híbrido, antes | reservadas, dia a dia | 0,65 | 0,95 | 0,79 |
| BM25 | ajuste, dia a dia | 0,78 | 0,94 | 0,89 |
| TF-IDF | ajuste, dia a dia | 0,81 | 0,94 | 0,90 |
| Híbrido (RRF) | ajuste, diretas | 0,95 | 1,00 | 1,00 |
| Híbrido (RRF) | ajuste, paráfrases | 0,10 | 0,60 | 0,32 |
| Híbrido (RRF) | ajuste, dia a dia | 0,82 | 0,94 | 0,91 |
| Híbrido (RRF) | reservadas, dia a dia | 0,82 | 0,97 | 0,93 |

As paráfrases pioraram no primeiro lugar: com stemming e títulos, mais seções compartilham algum termo com a pergunta.

**A fusão quase não traz ganho aqui.** BM25 e TF-IDF usam os mesmos termos e erram em perguntas parecidas. O RRF passa a fazer sentido quando o segundo ranking é denso. Essa configuração está implementada e testada com respostas simuladas, mas **ainda não foi medida** com um modelo real (`python -m evaluation.run --embeddings ollama`, que inclui o limiar denso padrão na grade).

O conjunto é pequeno e foi escrito pelo mesmo autor do projeto, inclusive as perguntas reservadas: serve para comparar configurações e detectar regressões, não para estimar qualidade em produção. Os testes fixam mínimos próximos dos valores atuais para as perguntas de ajuste (Recall@3, seções certas e recusas), então uma queda reprova o CI. As reservadas não têm mínimo, para não virarem alvo de ajuste.

## Decisões e limitações

- **RRF ordena, não mede relevância.** O score só depende da posição: o primeiro resultado de uma pergunta absurda pontua como o de uma pergunta perfeita. Por isso `hybrid_score` não deve ser lido como confiança.
- **O filtro mede quanto da pergunta está no trecho.** `term_coverage` soma o IDF dos termos encontrados e divide pelo total da pergunta. Repetir uma palavra não aumenta o valor e o tamanho do trecho não o reduz. Termos que só aparecem nos títulos acima da seção valem metade. Com embeddings densos, basta a cobertura ou o cosseno: "erro 429" passa pelos termos exatos mesmo com cosseno baixo.
- **O filtro não entende sinônimos nem contexto.** Uma palavra que não existe nos documentos pesa muito, seja ela o assunto ("telefone do suporte") ou só um verbo comum ("por quanto tempo os logs ficam guardados?"). Em bases pequenas, uma pergunta curta com uma palavra desconhecida e um único termo exato, como "como agendo um rollback?", é recusada, embora a versão anterior a respondesse. Verbos genéricos de pergunta ("funciona", "evitar", "causa"...) são ignorados para reduzir isso, mas a lista é fixa. Cumprimentos são descartados, mas uma frase de contexto antes da pergunta ainda pode causar recusa. Resolver isso depende de embeddings.
- **Preço é um caso tratado à parte.** Valores como "R$ 10" contam como a palavra "preço", e "custa" equivale a ela. É uma regra geral de vocabulário, e a seção do erro 429 ainda aparece como segunda fonte em "Quanto custa o plano Pro?", porque cita o plano Pro.
- **O filtro de prompt injection é uma heurística.** São expressões regulares que barram frases conhecidas em português e inglês. Reformular a frase basta para passar, uma pergunta legítima que cite a frase inteira é bloqueada, e o conteúdo dos documentos não é verificado. Não trate como barreira de segurança.
- **`/ingest` só lê dentro de `DOCS_DIR`.** Links simbólicos e `..` são resolvidos antes da checagem. A chave é opcional e vem desligada; defina `INGEST_API_KEY` antes de expor a API.
- **Não há autenticação nos demais endpoints.** Quem souber um `session_id` continua aquela conversa.
- **Tudo fica em memória, em um único processo.** Índice, cache e sessões se perdem ao reiniciar e não são compartilhados entre workers. A busca percorre todos os chunks, o que atende bases pequenas.
- **A busca usa só a pergunta atual.** O histórico vai para o LLM, mas "e no plano Starter?" não é reescrita com o contexto anterior. Uma continuação sem termos próprios, como "pode detalhar mais?", é recusada antes de chegar ao LLM.
- **O stemming é leve.** Remove sufixos comuns do português, sem dicionário: junta "cancelo" e "cancelamento", mas não verbos irregulares, e às vezes une palavras sem relação, como "mês" e "mesa".
- **Chamadas lentas ao LLM ocupam as threads do servidor.** `/health` continua respondendo, mas outras perguntas esperam na fila.

## Desenvolvimento

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && mypy
pytest --cov
```

## Licença

[MIT](LICENSE)
