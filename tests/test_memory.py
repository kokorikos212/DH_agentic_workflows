"""Session memory unit tests (offline)."""

from agent.memory import SessionMemory


def test_appends_messages():
    memory = SessionMemory(max_turns=5)
    memory.add_user_message("hello")
    memory.add_assistant_message("hi there")
    assert memory.history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]


def test_sliding_window_trims_oldest_pairs():
    memory = SessionMemory(max_turns=2)
    for i in range(4):
        memory.add_user_message(f"u{i}")
        memory.add_assistant_message(f"a{i}")
    # Only the last 2 turns (4 messages) survive.
    assert [msg["content"] for msg in memory.history] == ["u2", "a2", "u3", "a3"]
    assert len(memory) == 4


def test_get_messages_prepends_system_prompt():
    memory = SessionMemory(max_turns=2)
    memory.add_user_message("hello")
    messages = memory.get_messages("SYSTEM")
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    assert messages[1] == {"role": "user", "content": "hello"}


def test_clear_resets_memory():
    memory = SessionMemory()
    memory.add_user_message("x")
    memory.add_assistant_message("y")
    memory.clear()
    assert memory.history == []
    assert len(memory) == 0


def test_zero_turns_retains_nothing():
    memory = SessionMemory(max_turns=0)
    memory.add_user_message("x")
    memory.add_assistant_message("y")
    assert memory.history == []


def test_odd_message_count_keeps_recent_slice():
    memory = SessionMemory(max_turns=1)
    memory.add_user_message("u0")
    memory.add_assistant_message("a0")
    memory.add_user_message("u1")
    # Window = 2 messages: the latest pair-ish slice.
    assert [msg["content"] for msg in memory.history] == ["a0", "u1"]
