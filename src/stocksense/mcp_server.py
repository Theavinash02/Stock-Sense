"""MCP server for inventory lookups. Run: python -m stocksense.mcp_server"""
from mcp.server.mcpserver import MCPServer

from . import db

server = MCPServer("stocksense", instructions="Read-only access to simulated Walmart store inventory.")


@server.tool()
def query_inventory(item_id: str, store: str = "CA_1", as_of: str | None = None) -> dict:
    """Units on hand, units on order with arrival dates, lead time and unit cost for one item."""
    con = db.connect()
    as_of = as_of or db.latest_date(con, store)
    rows = db.query_inventory(con, store, as_of, [item_id])
    return rows[0] if rows else {"error": f"no item {item_id} in {store} on {as_of}"}


@server.tool()
def list_low_stock(store: str = "CA_1", max_days_of_cover: float = 3.0) -> list[dict]:
    """Items whose on-hand stock covers fewer than max_days_of_cover days of recent average sales."""
    con = db.connect()
    as_of = db.latest_date(con, store)
    sales = db.get_sales(con, store, until=as_of)
    recent = sales.sort_values("date").groupby("item_id").tail(28).groupby("item_id")["units"].mean()
    out = []
    for r in db.query_inventory(con, store, as_of):
        avg = float(recent.get(r["item_id"], 0))
        cover = r["on_hand"] / avg if avg > 0 else float("inf")
        if cover < max_days_of_cover:
            out.append({"item_id": r["item_id"], "on_hand": r["on_hand"], "avg_daily_sales": round(avg, 2),
                        "days_of_cover": round(cover, 1)})
    return sorted(out, key=lambda x: x["days_of_cover"])


if __name__ == "__main__":
    server.run()
