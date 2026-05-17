from typing import Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.memory import session_store
from app.tools import build_retrieval_tool, build_summarize_tool


SYSTEM_PROMPT = """You are a documentation assistant for a corpus of technical PDFs.

Rules:
1. Always call documentation_search before answering a factual question.
2. If one search isn't enough, search again with refined queries.
3. If a passage is long, call summarize_passage before drafting the answer.
4. Cite sources inline using bracket numbers from the tool output, e.g. [1], [2].
5. If the docs don't contain the answer, say so. Do not invent details.
6. Keep answers concise and well-structured.
"""


def build_agent(vector_store: FAISS, top_k: Optional[int] = None) -> RunnableWithMessageHistory:
    settings = get_settings()

    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
    )

    tools = [
        build_retrieval_tool(vector_store, top_k=top_k),
        build_summarize_tool(llm),
    ]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    agent = create_openai_tools_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        return_intermediate_steps=True,
        max_iterations=6,
        handle_parsing_errors=True,
    )

    return RunnableWithMessageHistory(
        executor,
        lambda session_id: session_store.get_history(session_id),
        input_messages_key="input",
        history_messages_key="chat_history",
    )
