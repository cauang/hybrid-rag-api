from src.services.conversation.memory import ConversationTurn
from src.services.retrieval.hybrid_index import RetrievalHit

SYSTEM_PROMPT = (
    "Voce e um assistente tecnico que responde apenas com base nos trechos de "
    "documentacao fornecidos no contexto. Se a informacao nao estiver no contexto, "
    "diga claramente que nao encontrou na base de conhecimento. Seja direto e cite a fonte."
)


def build_rag_prompt(
    question: str,
    hits: list[RetrievalHit],
    history: list[ConversationTurn] | None = None,
) -> str:
    """Build a grounded prompt combining retrieved context, recent history, and user query."""
    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        context_blocks.append(
            f"[{idx}] Fonte: {hit.chunk.source} ({hit.chunk.section})\n{hit.chunk.content}"
        )
    context_text = "\n\n".join(context_blocks)

    history_block = ""
    if history:
        turns = "\n".join(f"{turn.role}: {turn.content}" for turn in history[-4:])
        history_block = f"\nHistorico recente:\n{turns}\n"

    return (
        f"Contexto recuperado:\n{context_text}\n"
        f"{history_block}\n"
        f"Pergunta do usuario:\n{question}\n\n"
        "Resposta:"
    )
