from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversationTurn:
    role: str
    content: str


class ConversationMemory:
    """Bounded per-session conversation history."""

    def __init__(self, max_turns: int = 6) -> None:
        self._max_messages = max(2, max_turns * 2)
        self._sessions: dict[str, deque[ConversationTurn]] = defaultdict(
            lambda: deque(maxlen=self._max_messages)
        )

    def add_exchange(self, session_id: str, user_message: str, assistant_message: str) -> None:
        history = self._sessions[session_id]
        history.append(ConversationTurn(role="user", content=user_message))
        history.append(ConversationTurn(role="assistant", content=assistant_message))

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        if session_id not in self._sessions:
            return []
        return list(self._sessions[session_id])

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
