from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

from . import db
from .graph import build_graph, new_run

app = FastAPI(title="StockSense", version="0.1.0")
graph = build_graph()
pending = {}


class RunRequest(BaseModel):
    store: str = "CA_1"
    as_of: str | None = None
    item_ids: list[str] | None = None
    limit: int | None = 20
    forecaster: str = "lightgbm"
    budget: float | None = None
    require_approval: bool = False


class Decision(BaseModel):
    approve: bool


def _response(run_id, out):
    if "__interrupt__" in out:
        pending[run_id] = True
        return {"run_id": run_id, "status": "pending_approval", **out["__interrupt__"][0].value}
    return {"run_id": run_id, "status": out["status"], "as_of": out["as_of"], "results": out["results"]}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/runs")
def create_run(req: RunRequest):
    run_id, state, config = new_run(**req.model_dump())
    try:
        out = graph.invoke(state, config)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _response(run_id, out)


@app.post("/runs/{run_id}/decision")
def decide(run_id: str, decision: Decision):
    if not pending.pop(run_id, None):
        raise HTTPException(404, "no run waiting for approval with that id")
    out = graph.invoke(Command(resume="approve" if decision.approve else "reject"),
                       {"configurable": {"thread_id": run_id}})
    return _response(run_id, out)


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    df = db.get_recommendations(db.connect(), run_id)
    if df.empty:
        raise HTTPException(404, "run not found")
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@app.get("/inventory/{item_id}")
def inventory(item_id: str, store: str = "CA_1", as_of: str | None = None):
    con = db.connect()
    rows = db.query_inventory(con, store, as_of or db.latest_date(con, store), [item_id])
    if not rows:
        raise HTTPException(404, "item not found")
    return rows[0]
