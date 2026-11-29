"""Sample business tool sets and answer formatting for the Gradio demo (M7.4).

The tools are invented examples (no real company, product or API). The demo only shows
the calls the model would make; nothing is executed.
"""

import json
from dataclasses import dataclass
from typing import Any

from toolsense.schema import Tool
from toolsense.serve import CallRequest, CallResponse, ToolCaller


def _tool(name: str, description: str, props: dict[str, Any], required: list[str]) -> Tool:
    return Tool(
        name=name,
        description=description,
        parameters={"type": "object", "properties": props, "required": required},
    )


S = {"type": "string"}

TOOL_SETS: dict[str, list[Tool]] = {
    "Orders": [
        _tool(
            "get_order_status",
            "Look up the shipping status of an order",
            {"order_id": {**S, "description": "The order number, e.g. A123"}},
            ["order_id"],
        ),
        _tool(
            "cancel_order",
            "Cancel an order that hasn't shipped yet",
            {"order_id": S, "reason": {**S, "description": "Why the customer cancels"}},
            ["order_id"],
        ),
        _tool(
            "request_refund",
            "Start a refund for a delivered order",
            {"order_id": S, "amount": {"type": "number", "description": "Refund in USD"}},
            ["order_id", "amount"],
        ),
    ],
    "Calendar": [
        _tool(
            "create_event",
            "Add an event to the user's calendar",
            {
                "title": S,
                "date": {**S, "description": "YYYY-MM-DD"},
                "start_time": {**S, "description": "HH:MM, 24-hour"},
                "duration_minutes": {"type": "integer"},
            },
            ["title", "date", "start_time"],
        ),
        _tool(
            "list_events",
            "List the events on a given day",
            {"date": {**S, "description": "YYYY-MM-DD"}},
            ["date"],
        ),
    ],
    "CRM": [
        _tool(
            "find_customer",
            "Find a customer record by email address",
            {"email": S},
            ["email"],
        ),
        _tool(
            "create_lead",
            "Create a sales lead",
            {"name": S, "company": S, "email": S},
            ["name", "company"],
        ),
        _tool(
            "update_customer_phone",
            "Change the phone number on a customer record",
            {"customer_id": S, "phone": S},
            ["customer_id", "phone"],
        ),
    ],
}

EXAMPLES: dict[str, list[str]] = {
    "Orders": [
        "Where is my order A123?",
        "Please cancel order B-7781, I ordered the wrong size.",
        "I want a refund.",  # details missing: the right answer is []
        "What's the weather in Boston?",  # no tool fits: []
    ],
    "Calendar": [
        "Put 'Dentist' on my calendar for 2026-12-03 at 14:30 for 45 minutes.",
        "What do I have on 2026-12-01?",
        "Book me a flight to Chicago.",  # no tool fits: []
    ],
    "CRM": [
        "Look up the customer with email jane.doe@example.com.",
        "Add a lead: Priya Shah from Northwind Labs, priya@northwind.example.",
        "Change the phone number for customer C-1042.",  # phone missing: []
    ],
}


@dataclass(frozen=True)
class DemoAnswer:
    calls_json: str
    verdict: str
    details: str


def tools_text(name: str) -> str:
    """The tool set as editable JSON for the demo's text box."""
    return json.dumps([t.model_dump() for t in TOOL_SETS[name]], indent=2)


def answer(caller: ToolCaller, tools_json: str, message: str) -> DemoAnswer:
    """Run one request and describe the result for people, not machines."""
    try:
        tools = [Tool.model_validate(t) for t in json.loads(tools_json)]
        response: CallResponse = caller.call(CallRequest(tools=tools, message=message))
    except (ValueError, TypeError) as e:  # bad JSON, bad tool schema, or a refused request
        return DemoAnswer("", "Request refused", str(e)[:500])
    calls = json.dumps([c.model_dump() for c in response.calls], indent=2)
    if not response.valid:
        verdict = "Invalid answer (counts as wrong): " + "; ".join(response.errors)
    elif not response.calls:
        verdict = "No call: no tool fits, or required details are missing"
    else:
        names = ", ".join(c.name for c in response.calls)
        verdict = f"Valid call to {names}: known tool, arguments match its schema"
    details = (
        f"Model: {response.model} | constrained decoding: {response.constrained} | "
        f"latency: {response.latency_ms / 1000:.1f} s | raw output: {response.raw[:300]}"
    )
    return DemoAnswer(calls, verdict, details)
