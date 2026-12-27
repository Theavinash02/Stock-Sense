import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from stocksense import db
from stocksense.graph import build_graph, new_run, run_agent
from stocksense.llm import ScriptedModel, _call
from stocksense.simulate import SUPPLIERS


def test_agent_flags_and_orders(sample_db):
    run_id, out = run_agent(db_path=sample_db, forecaster="baseline")
    results = out["results"]
    assert len(results) == 24
    flagged = [r for r in results if r["risk"] != "low"]
    assert flagged, "sample data should produce some at-risk items"
    for r in results:
        if r["risk"] == "low":
            assert r["order_qty"] == 0
    for r in flagged:
        assert r["policy_checked"] == 1
        assert r["used_fallback"] == 0
        assert r["tools_called"][:2] == ["lookup_supplier_policy", "recommend_order"]
        if r["order_qty"]:
            assert r["order_qty"] % r["case_pack"] == 0 and r["order_qty"] >= r["moq"]
            assert str(r["order_qty"]) in r["explanation"]

    saved = db.get_recommendations(db.connect(sample_db), run_id)
    assert len(saved) == 24 and set(saved.status) == {"auto"}


def test_budget_limits_spend(sample_db):
    _, out = run_agent(db_path=sample_db, forecaster="baseline", budget=50)
    assert sum(r["order_cost"] for r in out["results"]) <= 50


def test_human_approval_interrupts_and_resumes(sample_db):
    graph = build_graph()
    run_id, state, config = new_run(db_path=sample_db, forecaster="baseline", require_approval=True)
    out = graph.invoke(state, config)
    assert "__interrupt__" in out
    assert out["__interrupt__"][0].value["orders"]
    assert db.get_recommendations(db.connect(sample_db), run_id).empty

    out = graph.invoke(Command(resume="reject"), config)
    assert out["status"] == "rejected"
    assert set(db.get_recommendations(db.connect(sample_db), run_id).status) == {"rejected"}


class LazyModel(ScriptedModel):
    def _next(self, messages):
        return AIMessage(content="Looks low, order some.")


def test_fallback_when_model_skips_tools(sample_db):
    _, out = run_agent(graph=build_graph(model=LazyModel()), db_path=sample_db, forecaster="baseline")
    flagged = [r for r in out["results"] if r["risk"] != "low"]
    assert flagged and all(r["used_fallback"] == 1 for r in flagged)
    pantry = SUPPLIERS["PantryCo"]
    for r in flagged:
        if r["item_id"].startswith(("FOODS_1", "FOODS_2")) and r["order_qty"]:
            assert r["order_qty"] % pantry["case_pack"] == 0


class MissingArgModel(ScriptedModel):
    def _next(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="done")
        return _call("recommend_order", item_id="x", moq=5)


class ZeroCasePackModel(ScriptedModel):
    def _next(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="done")
        return _call("recommend_order", item_id="x", moq=5, case_pack=0)


class LoopingModel(ScriptedModel):
    def _next(self, messages):
        return _call("query_inventory", item_id="x")


@pytest.mark.parametrize("model", [MissingArgModel(), ZeroCasePackModel(), LoopingModel()])
def test_bad_model_reply_does_not_stop_the_run(sample_db, model):
    _, out = run_agent(graph=build_graph(model=model), db_path=sample_db, forecaster="baseline")
    assert len(out["results"]) == 24
    flagged = [r for r in out["results"] if r["risk"] != "low"]
    assert flagged and all(r["used_fallback"] == 1 for r in flagged)
    assert all(str(r["order_qty"]) in r["explanation"] for r in flagged)


class WrongMoqModel(ScriptedModel):
    corrects: bool

    def _next(self, messages):
        errors = [m for m in messages if isinstance(m, ToolMessage) and m.status == "error"]
        if errors and not self.corrects:
            return AIMessage(content="Order 1 unit.")
        msg = super()._next(messages)
        for call in msg.tool_calls:
            if call["name"] == "recommend_order" and not errors:
                call["args"].update(moq=1, case_pack=1)
        return msg


@pytest.mark.parametrize("corrects", [True, False])
def test_made_up_supplier_values_never_reach_an_order(sample_db, corrects):
    _, out = run_agent(graph=build_graph(model=WrongMoqModel(corrects=corrects)), db_path=sample_db, forecaster="baseline")
    suppliers = {i["item_id"]: SUPPLIERS[i["supplier"]] for i in out["items"]}
    flagged = [r for r in out["results"] if r["risk"] != "low"]
    assert flagged
    for r in flagged:
        cfg = suppliers[r["item_id"]]
        assert (r["moq"], r["case_pack"]) == (cfg["moq"], cfg["case_pack"])
        assert r["order_qty"] % cfg["case_pack"] == 0
        assert r["used_fallback"] == (0 if corrects else 1)
