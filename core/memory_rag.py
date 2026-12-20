"""
Conversation memory system for tracking search history and context.

The session's history is a plain list of LangChain messages
(HumanMessage = what the recruiter did, AIMessage = what the system answered).
This replaces the deprecated ConversationBufferMemory: the list can be passed
straight into any chat model or prompt (e.g. as a MessagesPlaceholder).
"""

import logging
from typing import List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

logger = logging.getLogger(__name__)

class MemoryRAG:
    """
    Conversation memory system for maintaining search context and history
    """

    def __init__(self):
        """
        Start an empty message history for this session
        """
        self.messages: List[BaseMessage] = []

    def record_search(self, query: str, results_count: int):
        """
        Store the search query and the result count in conversation memory
        """
        self.messages.append(HumanMessage(content=f"Search: {query}"))
        self.messages.append(AIMessage(content=f"Found: {results_count} results"))

    def record_candidate_view(self, candidate_name: str):
        """
        Record viewed candidates
        """
        self.messages.append(HumanMessage(content=f"Viewed candidate: {candidate_name}"))
        self.messages.append(AIMessage(content=f"Candidate interaction recorded"))

    def get_recent_messages(self, last_n: int = 10) -> List[BaseMessage]:
        """Most recent messages, example, show in UI or add to the prompt"""
        return self.messages[-last_n:]

    def clear(self):
        """Clear session history"""
        self.messages = []

    def _user_messages_starting_with(self, prefix: str) -> List[str]:
        return [m.content for m in self.messages if isinstance(m, HumanMessage) and m.content.startswith(prefix)]

    def get_search_history(self) -> list:
        """Get recent search queries"""
        return [c.replace("Search: ", "") for c in self._user_messages_starting_with("Search: ")[-5]]

    def get_memory_stats(self):
        """Get simple memory stats"""
        return {
            "total_messages": len(self.messages),
            "search_count": len(self._user_messages_starting_with("Search: ")),
            "candidate_views": len(self._user_messages_starting_with("Viewed candidate: ")),
        }