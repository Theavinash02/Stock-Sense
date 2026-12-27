import json
import os
import re
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.rate_limiters import InMemoryRateLimiter


def provider():
    p = os.getenv("LLM_PROVIDER")
    if p:
        return p
    return "gemini" if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) else "scripted"


def get_chat_model():
    p = provider()
    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # free tier allows about 10 requests a minute
        limiter = InMemoryRateLimiter(requests_per_second=float(os.getenv("LLM_RPS", "0.15")), max_bucket_size=1)
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
            google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            temperature=0,
            max_retries=6,
            rate_limiter=limiter,
        )
    if p == "scripted":
        return ScriptedModel()
    raise ValueError(f"unknown LLM_PROVIDER {p}")


def message_text(msg):
    if isinstance(msg.content, str):
        return msg.content
    return "".join(part.get("text", "") for part in msg.content if isinstance(part, dict))


class ScriptedModel(BaseChatModel):
    """Fixed replies in place of a real LLM, for tests and running without an API key."""

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _next(self, messages):
        prompt = next(m for m in messages if isinstance(m, HumanMessage))
        item_id = re.search(r"item_id: (\S+)", prompt.content).group(1)
        results = {m.name: m.content for m in messages if isinstance(m, ToolMessage) and m.status != "error"}

        if "lookup_supplier_policy" not in results:
            return _call("lookup_supplier_policy", item_id=item_id, question="minimum order quantity and case pack")

        if "recommend_order" not in results:
            policy = results["lookup_supplier_policy"]
            moq = re.search(r"Minimum order quantity: (\d+)", policy)
            pack = re.search(r"Case pack: (\d+)", policy)
            return _call(
                "recommend_order",
                item_id=item_id,
                moq=int(moq.group(1)) if moq else 1,
                case_pack=int(pack.group(1)) if pack else 1,
            )

        r = json.loads(results["recommend_order"])
        text = (
            f"{item_id} has {r['on_hand']:g} units on hand and {r['on_order']:g} on order. "
            f"Expected demand over the {r['lead_time_days']}-day lead time is {r['forecast_lead_time']:g} units, "
            f"and the reorder point is {r['reorder_point']:g} units. "
        )
        if r["stockout_day"]:
            text += f"At the forecast rate it runs out on day {r['stockout_day']}. "
        text += (
            f"Recommend ordering {r['order_qty']} units ({r['rule']}; {r['supplier']} requires a minimum of "
            f"{r['moq']} units in cases of {r['case_pack']})."
        )
        return AIMessage(content=text)


def _call(name, **args):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}],
    )
