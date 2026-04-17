from langgraph.graph import StateGraph
from typing import TypedDict

from agents.router_agent import route_query
from agents.nl2sql_agent import generate_sql, execute_sql
from agents.rag_agent import rag_pipeline
from agents.prediction_agent import predict_and_explain
from agents.response_generator import generate_final
from memory.memory import memory


class State(TypedDict):
    query: str
    route: str
    sql: str
    rag: str
    pred: str
    final: str


def router_node(state):
    return {"route": route_query(state["query"])}


def sql_node(state):
    sql = generate_sql(state["query"])
    res = execute_sql(sql)
    return {"sql": str(res)}


def rag_node(state):
    return {"rag": rag_pipeline(state["query"])}


def pred_node(state):
    p, e = predict_and_explain([50, 1, 25, 120, 1])
    return {"pred": f"{p} | {e}"}


def final_node(state):
    result = generate_final(
        state["query"],
        state.get("sql"),
        state.get("rag"),
        state.get("pred")
    )

    memory.add(state["query"], result)
    return {"final": result}


def build_graph():

    g = StateGraph(State)

    g.add_node("router", router_node)
    g.add_node("sql", sql_node)
    g.add_node("rag", rag_node)
    g.add_node("pred", pred_node)
    g.add_node("final", final_node)

    g.set_entry_point("router")

    g.add_conditional_edges(
        "router",
        lambda s: s["route"],
        {
            "sql": "sql",
            "rag": "rag",
            "prediction": "pred"
        }
    )

    # ✅ FIXED FLOW
    g.add_edge("sql", "final")
    g.add_edge("rag", "final")
    g.add_edge("pred", "final")

    return g.compile()