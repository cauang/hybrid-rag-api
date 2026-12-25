import threading
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversationTurn:
    role: str
    content: str


class ConversationMemory:
    """Recent turns per session, bounded in turns and in sessions (least recently used go first).

    A turn is a question with its answer. `max_turns=0` keeps no history.
    """

    def __init__(self, max_turns: int = 6, max_sessions: int = 1000) -> None:
        self._max_messages = max_turns * 2
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, deque[ConversationTurn]] = OrderedDict()
        self._lock = threading.Lock()

    def add_exchange(self, session_id: str, user_message: str, assistant_message: str) -> None:
        with self._lock:
            history = self._sessions.setdefault(session_id, deque(maxlen=self._max_messages))
            history.append(ConversationTurn(role="user", content=user_message))
            history.append(ConversationTurn(role="assistant", content=assistant_message))
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
