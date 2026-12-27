import pandas as pd
import streamlit as st
from langgraph.types import Command

from stocksense import db
from stocksense.graph import build_graph, new_run
from stocksense.llm import provider

st.set_page_config(page_title="StockSense", layout="wide")
st.title("StockSense: stock-out prevention agent")
st.caption(f"Store CA_1 · Walmart M5 sales · simulated inventory · model: {provider()}")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()
con = db.connect()

with st.sidebar:
    as_of = st.text_input("As of date", db.latest_date(con))
    limit = st.slider("Items to check", 5, 300, 20)
    forecaster = st.radio("Forecaster", ["lightgbm", "baseline"])
    use_budget = st.checkbox("Limit spend")
    budget = st.number_input("Budget ($)", 0.0, 100000.0, 500.0) if use_budget else None
    approval = st.checkbox("Require approval before ordering", True)
    go = st.button("Run agent", type="primary")


def show(results):
    df = pd.DataFrame(results)
    risk_order = {"high": 0, "medium": 1, "low": 2}
    df = df.sort_values(["risk", "order_qty"], key=lambda s: s.map(risk_order) if s.name == "risk" else -s)
    c1, c2, c3 = st.columns(3)
    c1.metric("Items checked", len(df))
    c2.metric("At risk", int((df.risk != "low").sum()))
    c3.metric("Order cost", f"${df.order_cost.sum():,.2f}")
    st.dataframe(
        df[["item_id", "risk", "on_hand", "on_order", "forecast_lead_time", "reorder_point", "stockout_day",
            "order_qty", "order_cost"]],
        hide_index=True, width="stretch",
    )
    for r in df[df.order_qty > 0].itertuples():
        with st.expander(f"{r.item_id}: order {r.order_qty} ({r.risk} risk)"):
            st.write(r.explanation)


if go:
    run_id, state, config = new_run(as_of=as_of, limit=limit, forecaster=forecaster, budget=budget,
                                    require_approval=approval)
    with st.spinner("Running agent..."):
        out = graph.invoke(state, config)
    st.session_state.run = {"id": run_id, "config": config, "out": out}

run = st.session_state.get("run")
if run:
    out = run["out"]
    show(out["results"])
    if "__interrupt__" in out:
        info = out["__interrupt__"][0].value
        st.warning(f"{len(info['orders'])} orders totalling ${info['total_cost']:,.2f} are waiting for approval.")
        a, b = st.columns(2)
        decision = "approve" if a.button("Approve orders") else "reject" if b.button("Reject") else None
        if decision:
            run["out"] = graph.invoke(Command(resume=decision), run["config"])
            st.rerun()
    else:
        st.success(f"Run {run['id']} saved with status: {out['status']}")
