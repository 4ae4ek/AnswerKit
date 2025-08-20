from typing import TypedDict, List, Optional
import string # Import string module for punctuation

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from config.bot_config import (
    FAQ_DATABASE, LLM_PROVIDER, OPENAI_CONFIG, GROQ_CONFIG
)


class AgentState(TypedDict, total=False):
    question: str
    history: List[str]
    system_prompt: str
    faq_answer: Optional[str]
    answer: Optional[str]
    task_summary: Optional[str]


def lookup_faq(question: str) -> Optional[str]:
    ql = question.lower()
    for _, questions in FAQ_DATABASE.items():
        for fq, ans in questions.items():
            # Clean punctuation from faq question words
            faq_words = [word.strip(string.punctuation) for word in fq.lower().split()]
            if all(w in ql for w in faq_words if w):
                return ans
    return None


async def faq_node(state: AgentState) -> AgentState:
    return {"faq_answer": lookup_faq(state["question"]) }


async def llm_node(state: AgentState) -> AgentState:
    if LLM_PROVIDER == "groq":
        llm = ChatGroq(
            model=GROQ_CONFIG["model"],
            temperature=GROQ_CONFIG["temperature"],
            groq_api_key=GROQ_CONFIG["api_key"]
        )
    else: # Default to openai
        llm = ChatOpenAI(
            model=OPENAI_CONFIG["model"], 
            temperature=OPENAI_CONFIG["temperature"],
            openai_api_key=OPENAI_CONFIG["api_key"]
        )

    history = state.get("history") or []
    ctx = ""
    if history:
        ctx = "Предыдущие сообщения:\n" + "\n".join(history[-3:]) + "\n\n"
    summary = state.get("task_summary") or ""
    sys = state["system_prompt"]
    if summary:
        sys = sys + "\n\nКраткое резюме задачи (контекст):\n" + summary.strip()
    messages = [SystemMessage(content=sys), HumanMessage(content=f"{ctx}Вопрос: {state['question']}")]
    result = await llm.ainvoke(messages)
    content = getattr(result, "content", "") or ""
    if not content.strip():
        content = "Не удалось получить ответ от модели. Попробуйте переформулировать вопрос."
    return {"answer": content.strip()}


def _route_after_faq(state: AgentState) -> str:
    return "end" if state.get("faq_answer") else "llm"


def _build_graph():
    g = StateGraph(AgentState)
    g.add_node("faq", faq_node)
    g.add_node("llm", llm_node)
    g.set_entry_point("faq")
    g.add_conditional_edges("faq", _route_after_faq, {"llm": "llm", "end": END})
    g.add_edge("llm", END)
    return g.compile()


async def run_agent(question: str, history: List[str], system_prompt: str, task_summary: Optional[str] = None) -> str:
    app = _build_graph()
    out = await app.ainvoke({"question": question, "history": history, "system_prompt": system_prompt, "task_summary": task_summary})
    if out.get("faq_answer"):
        return out["faq_answer"]
    return out.get("answer", "")


