from collections import defaultdict

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage


class InMemoryChatHistory(BaseChatMessageHistory):
    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []

    def add_messages(self, messages: list[BaseMessage]) -> None:
        self.messages.extend(messages)

    def clear(self) -> None:
        self.messages = []


class SessionMemoryStore:
    def __init__(self) -> None:
        self._sessions: dict[str, InMemoryChatHistory] = defaultdict(InMemoryChatHistory)

    def get_history(self, session_id: str) -> InMemoryChatHistory:
        return self._sessions[session_id]

    def clear(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].clear()


session_store = SessionMemoryStore()
