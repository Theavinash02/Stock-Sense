"""LangGraph agent.

load_inventory -> forecast -> assess_risk -> investigate (one per at-risk item) -> finalize -> approval -> write_results
"""
import json
import operator
import os
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Send, interrupt

from . import db, forecast
from .inventory_math import allocate_budget, assess_item, order_quantity
from .llm import get_chat_model, message_text
from .simulate import review_period
from .tools import TOOLS

SYSTEM_PROMPT = """You are an inventory replenishment analyst for a Walmart store.
You get one item that is at risk of running out. Do this:
1. Call lookup_supplier_policy to find the supplier's minimum order quantity and case pack.
2. Call recommend_order with those exact values.
3. Answer with 3 to 5 plain sentences for a store manager: units on hand and on order, expected
   demand over the lead time, the reorder point, the recommended order quantity, and which supplier
   rule shaped it. Use only numbers from the item summary or tool results. Never invent numbers.
Other tools are available if you need to double-check something."""


class ItemState(TypedDict):
    messages: Annotated[list, add_messages]
    item: dict


class RunState(TypedDict, total=False):
    run_id: str
    store: str
    as_of: str
    item_ids: list
    limit: int
    forecaster: str
    budget: float
    require_approval: bool
    db_path: str
    items: list
    investigated: Annotated[list, operator.add]
    results: list
    status: str


def item_summary(item):
    return (
        f"item_id: {item['item_id']}\n"
        f"supplier: {item['supplier']}\n"
        f"as of: {item['as_of']}\n"
        f"risk: {item['risk']}\n"
        f"on hand: {item['on_hand']:g} units, on order: {item['on_order']:g} units (arrivals: {item['arrivals']})\n"
        f"lead time: {item['lead_time_days']} days, next order opportunity in {item['review_period']:.1f} days\n"
        f"forecast demand over lead time: {item['forecast_lead_time']} units "
        f"(avg {item['daily_mean']}/day, sd {item['daily_sigma']}/day)\n"
        f"reorder point: {item['reorder_point']} (safety stock {item['safety_stock']})\n"
        f"projected stock-out day: {item['stockout_day'] or 'none in next 14 days'}"
    )


def fallback_explanation(item, order):
    return (
        f"{item['item_id']} has {item['on_hand']:g} units on hand and {item['on_order']:g} on order, against a "
        f"reorder point of {item['reorder_point']:g}. Recommend ordering {order['order_qty']} units ({order['rule']}; "
        f"{item['supplier']} requires a minimum of {order['moq']} units in cases of {order['case_pack']}). "
        "Calculated from the supplier record because the model gave no valid order."
    )


def build_item_agent(model=None):
    model = (model or get_chat_model()).bind_tools(TOOLS)

    def agent(state: ItemState):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(ItemState)
    g.add_node("agent", agent)
    # errors go back to the model so it can retry
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


def build_graph(model=None, checkpointer=None):
    item_agent = build_item_agent(model)

    def load_inventory(state: RunState):
        con = db.connect(state.get("db_path"))
        as_of = state.get("as_of") or db.latest_date(con, state["store"])
        items = db.query_inventory(con, state["store"], as_of, state.get("item_ids"))
        items = sorted(items, key=lambda r: r["item_id"])[: state.get("limit") or None]
        if not items:
            raise ValueError(f"no inventory for store {state['store']} on {as_of}")
        return {"as_of": as_of, "items": items}

    def run_forecast(state: RunState):
        con = db.connect(state.get("db_path"))
        ids = [i["item_id"] for i in state["items"]]
        sales = db.get_sales(con, state["store"], until=state["as_of"], item_ids=ids)
        model_path = Path(os.getenv("STOCKSENSE_MODEL", forecast.MODEL_PATH))
        if state.get("forecaster", "lightgbm") == "lightgbm" and model_path.exists():
            fc = forecast.Forecaster.load(model_path).predict(sales, db.get_calendar(con), state["as_of"])
        else:
            fc = forecast.baseline_forecast(sales, state["as_of"])
        fc["sigma"] = forecast.daily_sigma(fc)

        by_item = {k: g.sort_values("date") for k, g in fc.groupby("item_id")}
        items = []
        for it in state["items"]:
            g = by_item[it["item_id"]]
            it = {**it, "forecast": [
                {"date": r.date, "mean": round(r.mean, 2), "p10": round(r.p10, 2), "p90": round(r.p90, 2)}
                for r in g.itertuples()
            ], "sigma": g["sigma"].tolist()}
            items.append(it)
        return {"items": items}

    def assess_risk(state: RunState):
        items = []
        for it in state["items"]:
            means = [d["mean"] for d in it["forecast"]]
            a = assess_item(it, means, it["sigma"], state["as_of"], review_period(it["supplier"]))
            items.append({**it, **a, "store_id": state["store"], "as_of": state["as_of"], "db_path": state.get("db_path")})
        return {"items": items}

    def route_at_risk(state: RunState):
        sends = [Send("investigate", {"item": it}) for it in state["items"] if it["risk"] != "low"]
        return sends or "finalize"

    def investigate(payload):
        item = payload["item"]
        start = time.time()
        try:
            msgs = item_agent.invoke(
                {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(item_summary(item))], "item": item},
                {"recursion_limit": 14},
            )["messages"]
        except GraphRecursionError:
            msgs = []
        tool_msgs = {m.name: m for m in msgs if isinstance(m, ToolMessage) and m.status != "error"}
        ai_msgs = [m for m in msgs if isinstance(m, AIMessage)]
        tokens = sum((m.usage_metadata or {}).get("total_tokens", 0) for m in ai_msgs)

        rec = {"item_id": item["item_id"], "risk": item["risk"]}
        if "recommend_order" in tool_msgs:
            order = json.loads(tool_msgs["recommend_order"].content)
            explanation = message_text(ai_msgs[-1]).strip()
            used_fallback = False
        else:
            # no valid order from the model, so use the supplier table
            sup = db.get_supplier(db.connect(item.get("db_path")), item["supplier"])
            order = {**order_quantity(item["position"], item["reorder_point"], sup["moq"], sup["case_pack"]),
                     "moq": sup["moq"], "case_pack": sup["case_pack"]}
            explanation = fallback_explanation(item, order)
            used_fallback = True

        rec.update({
            "order_qty": order["order_qty"],
            "moq": order["moq"],
            "case_pack": order["case_pack"],
            "explanation": explanation,
            "policy_checked": int("lookup_supplier_policy" in tool_msgs),
            "used_fallback": int(used_fallback),
            "tools_called": [m.name for m in msgs if isinstance(m, ToolMessage)],
            "tokens": tokens,
            "seconds": round(time.time() - start, 2),
        })
        return {"investigated": [rec]}

    def finalize(state: RunState):
        found = {r["item_id"]: r for r in state.get("investigated", [])}
        results = []
        for it in state["items"]:
            base = {k: it[k] for k in ("item_id", "risk", "on_hand", "on_order", "lead_time_days",
                                       "forecast_lead_time", "reorder_point", "safety_stock", "stockout_day")}
            base.update(unit_cost=it["unit_cost"], sell_price=it["sell_price"] or it["unit_cost"])
            if it["item_id"] in found:
                base.update(found[it["item_id"]])
            else:
                base.update(order_qty=0, policy_checked=0, used_fallback=0, tokens=0, explanation=(
                    f"Inventory position {it['position']:g} is above the reorder point {it['reorder_point']:g}; no order needed."
                ))
            results.append(base)

        if state.get("budget"):
            orders = [r for r in results if r["order_qty"] > 0]
            allowed = allocate_budget(orders, state["budget"])
            for r in orders:
                if allowed[r["item_id"]] < r["order_qty"]:
                    r["explanation"] += f" Cut from {r['order_qty']} to {allowed[r['item_id']]} units to fit the budget."
                    r["order_qty"] = allowed[r["item_id"]]

        for r in results:
            r["order_cost"] = round(r["order_qty"] * r["unit_cost"], 2)
        return {"results": results}

    def route_approval(state: RunState):
        needs = state.get("require_approval") and any(r["order_qty"] > 0 for r in state["results"])
        return "approval" if needs else "write_results"

    def approval(state: RunState):
        orders = [{"item_id": r["item_id"], "order_qty": r["order_qty"], "order_cost": r["order_cost"]}
                  for r in state["results"] if r["order_qty"] > 0]
        decision = interrupt({"run_id": state["run_id"], "orders": orders,
                              "total_cost": round(sum(o["order_cost"] for o in orders), 2)})
        return {"status": "approved" if decision in (True, "approve", "approved") else "rejected"}

    def write_results(state: RunState):
        status = state.get("status") or "auto"
        con = db.connect(state.get("db_path"))
        db.save_recommendations(con, state["run_id"], state["store"], state["as_of"], state["results"], status)
        return {"status": status}

    g = StateGraph(RunState)
    g.add_node("load_inventory", load_inventory)
    g.add_node("forecast", run_forecast)
    g.add_node("assess_risk", assess_risk)
    g.add_node("investigate", investigate)
    g.add_node("finalize", finalize)
    g.add_node("approval", approval)
    g.add_node("write_results", write_results)

    g.add_edge(START, "load_inventory")
    g.add_edge("load_inventory", "forecast")
    g.add_edge("forecast", "assess_risk")
    g.add_conditional_edges("assess_risk", route_at_risk, ["investigate", "finalize"])
    g.add_edge("investigate", "finalize")
    g.add_conditional_edges("finalize", route_approval, ["approval", "write_results"])
    g.add_edge("approval", "write_results")
    g.add_edge("write_results", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def new_run(store="CA_1", as_of=None, item_ids=None, limit=None, forecaster="lightgbm", budget=None,
            require_approval=False, db_path=None):
    run_id = uuid.uuid4().hex[:12]
    state = {"run_id": run_id, "store": store, "as_of": as_of, "item_ids": item_ids, "limit": limit,
             "forecaster": forecaster, "budget": budget, "require_approval": require_approval,
             "db_path": db_path, "investigated": []}
    return run_id, state, {"configurable": {"thread_id": run_id}, "max_concurrency": int(os.getenv("MAX_PARALLEL_ITEMS", "4"))}


def run_agent(graph=None, **kwargs):
    graph = graph or build_graph()
    run_id, state, config = new_run(**kwargs)
    out = graph.invoke(state, config)
    return run_id, out
