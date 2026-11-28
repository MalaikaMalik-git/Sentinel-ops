from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.diagnosis import diagnose
from app.agents.triage import triage_alarm


class AgentState(TypedDict):
    """What the graph remembers. Triage fills service and severity. Diagnosis fills the rest."""

    alarm: str
    service: str
    severity: str
    matched: bool
    citation: str
    summary: str
    score: float


def triage_node(state: AgentState) -> dict:
    """Read the alarm, write the service and the severity back onto the state."""
    result = triage_alarm(state["alarm"])
    return {"service": result.service, "severity": result.severity}


def diagnosis_node(state: AgentState) -> dict:
    """Search the primary service only, then cite the chunk or record that nothing matched."""
    result = diagnose(state["alarm"], state["service"])
    return {
        "matched": result.matched,
        "citation": result.citation,
        "summary": result.summary,
        "score": result.score,
    }


def build_graph():
    """Triage runs first. Diagnosis reads the service triage just wrote."""
    graph = StateGraph(AgentState)
    graph.add_node("triage", triage_node)
    graph.add_node("diagnosis", diagnosis_node)
    graph.add_edge(START, "triage")
    graph.add_edge("triage", "diagnosis")
    graph.add_edge("diagnosis", END)
    return graph.compile()


graph = build_graph()