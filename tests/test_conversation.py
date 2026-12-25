import threading

from src.services.conversation import cache as cache_module
from src.services.conversation.cache import TTLCache
from src.services.conversation.memory import ConversationMemory


def test_cache_expires_entries_after_the_ttl(monkeypatch):
    now = 100.0
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now)
    cache: TTLCache[str] = TTLCache(ttl_seconds=10)
    cache.set("k", "v")
    now = 109.9
    assert cache.get("k") == "v"
    now = 110.0
    assert cache.get("k") is None


def test_cache_read_is_not_interleaved_with_a_clear(monkeypatch):
    cache: TTLCache[str] = TTLCache()
    cache.set("k", "v")
    clear = threading.Thread(target=cache.clear)

    def clear_while_the_entry_is_checked() -> float:
        clear.start()
        clear.join(timeout=0.1)
        return 0.0

    monkeypatch.setattr(cache_module.time, "monotonic", clear_while_the_entry_is_checked)
    assert cache.get("k") == "v"
    clear.join(timeout=5)
    assert cache.get("k") is None


def test_cache_evicts_the_least_recently_used_entry():
    cache: TTLCache[int] = TTLCache(max_items=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.set("c", 3)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_cache_can_be_disabled_and_cleared():
    for disabled in (TTLCache[int](ttl_seconds=0), TTLCache[int](max_items=0)):
        disabled.set("a", 1)
        assert disabled.get("a") is None
    cache: TTLCache[int] = TTLCache()
    cache.set("a", 1)
    cache.clear()
    assert cache.get("a") is None


def test_memory_keeps_only_the_latest_turns_of_each_session():
    memory = ConversationMemory(max_turns=2)
    for i in range(3):
        memory.add_exchange("s1", f"q{i}", f"a{i}")
    memory.add_exchange("s2", "other", "reply")
    assert [t.content for t in memory.get_history("s1")] == ["q1", "a1", "q2", "a2"]
    assert [t.role for t in memory.get_history("s2")] == ["user", "assistant"]


def test_memory_drops_the_least_recently_used_session():
    memory = ConversationMemory(max_sessions=2)
    for session_id in ("a", "b", "a", "c"):
        memory.add_exchange(session_id, "q", "a")
    assert memory.get_history("b") == []
    assert len(memory.get_history("a")) == 4


def test_memory_clear_and_unknown_session():
    memory = ConversationMemory()
    memory.add_exchange("a", "q", "a")
    memory.clear("a")
    memory.clear("never-seen")
    assert memory.get_history("a") == []
