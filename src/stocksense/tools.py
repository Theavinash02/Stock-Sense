"""Tools the LLM can call for one at-risk item. `state` is injected by LangGraph and hidden from the model."""
import json
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from . import db
from .inventory_math import order_quantity, reorder_point as rop_formula
from .rag import get_index


@tool
def query_inventory(item_id: str, state: Annotated[dict, InjectedState]) -> str:
    """Current stock for the item: units on hand, units on order with arrival dates, lead time and costs."""
    item = state["item"]
    con = db.connect(item["db_path"])
    rows = db.query_inventory(con, item["store_id"], item["as_of"], [item_id])
    return json.dumps(rows[0] if rows else {"error": f"unknown item {item_id}"}, default=str)


@tool
def forecast_demand(item_id: str, horizon_days: int, state: Annotated[dict, InjectedState]) -> str:
    """Daily demand forecast for the next horizon_days (max 14) with a 10th-90th percentile band."""
    item = state["item"]
    h = max(1, min(horizon_days, len(item["forecast"])))
    days = item["forecast"][:h]
    return json.dumps({
        "item_id": item_id,
        "days": days,
        "total_mean": round(sum(d["mean"] for d in days), 2),
    })


@tool
def reorder_point(item_id: str, state: Annotated[dict, InjectedState], service_level: float = 0.95) -> str:
    """Safety stock and reorder point for the item at a target service level (default 0.95)."""
    item = state["item"]
    out = rop_formula(
        item["daily_mean"], item["daily_sigma"], item["lead_time_days"], item["review_period"],
        item.get("lead_time_std", 0), service_level,
    )
    return json.dumps({"item_id": item_id, "service_level": service_level, **out})


@tool
def lookup_supplier_policy(item_id: str, question: str, state: Annotated[dict, InjectedState]) -> str:
    """Search the item's supplier policy documents. Use it to find the minimum order quantity,
    case pack, order days, lead times, shelf-life limits and substitution rules."""
    supplier = state["item"]["supplier"]
    hits = get_index().search(f"{question} {item_id}", k=2, supplier=supplier)
    return "\n\n".join(f"[{h['source']} > {h['section']}]\n{h['text']}" for h in hits)


@tool
def recommend_order(item_id: str, moq: int, case_pack: int, state: Annotated[dict, InjectedState]) -> str:
    """Compute the order quantity: order up to the reorder point, then apply the supplier's
    minimum order quantity (moq) and case pack. Take moq and case_pack from the supplier policy."""
    item = state["item"]
    sup = db.get_supplier(db.connect(item["db_path"]), item["supplier"])
    if (moq, case_pack) != (sup["moq"], sup["case_pack"]):
        raise ValueError(
            f"moq={moq}, case_pack={case_pack} do not match the supplier record for {item['supplier']}. "
            "Read both values from lookup_supplier_policy and try again."
        )
    q = order_quantity(item["position"], item["reorder_point"], moq, case_pack)
    return json.dumps({
        "item_id": item_id,
        "supplier": item["supplier"],
        "on_hand": item["on_hand"],
        "on_order": item["on_order"],
        "position": item["position"],
        "lead_time_days": item["lead_time_days"],
        "forecast_lead_time": item["forecast_lead_time"],
        "reorder_point": item["reorder_point"],
        "stockout_day": item["stockout_day"],
        "moq": moq,
        "case_pack": case_pack,
        **q,
        "order_cost": round(q["order_qty"] * item["unit_cost"], 2),
    })


TOOLS = [lookup_supplier_policy, recommend_order, query_inventory, forecast_demand, reorder_point]
