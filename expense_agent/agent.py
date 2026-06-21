# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import json
import os
import re
from typing import Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load env variables first to see if we should use Vertex AI
load_dotenv()

# Default to Vertex AI unless explicitly set to False/Studio
use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "True").lower() == "true"

if use_vertex:
    import google.auth

    try:
        _, project_id = google.auth.default()
        os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
    except Exception:
        # Fallback if credentials aren't set up yet
        pass
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
else:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"

from google.adk.workflow import Workflow, START, node
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.apps import App
from google.genai import types

from expense_agent import config


# Define Pydantic model for structured I/O
class Expense(BaseModel):
    amount: float = Field(description="Amount of the expense in USD")
    submitter: str = Field(
        description="Name or email of the employee submitting the expense"
    )
    category: str = Field(
        description="Expense category (e.g. Travel, Meals, Software, Equipment)"
    )
    description: str = Field(
        description="Short description of the items or services purchased"
    )
    date: str = Field(description="Date of the transaction (e.g. YYYY-MM-DD)")


class RiskAssessment(BaseModel):
    risk_score: int = Field(
        description="Risk score from 1 to 10 evaluating potential policy violation or fraud risk"
    )
    risk_factors: list[str] = Field(
        description="List of risk factors or anomalies identified in the expense details"
    )
    alert_raised: bool = Field(
        description="True if risk_score is high (e.g. >= 7) and requires explicit alerts"
    )
    explanation: str = Field(
        description="Reasoning behind the risk score and assessment"
    )


# Node 1: Parser Node - Extracts expense details from JSON/PubSub payload
def parse_input_event(ctx: Context, node_input: Any) -> dict:
    raw_data = None
    if isinstance(node_input, dict):
        raw_data = node_input
    elif hasattr(node_input, "parts") and node_input.parts:
        text = "".join(part.text for part in node_input.parts if part.text)
        # Check if this is a resumption event containing a decision
        if text.strip().lower() in [
            "approve",
            "approved",
            "reject",
            "rejected",
            "yes",
            "no",
            "y",
            "n",
        ]:
            return ctx.state.get("expense", {})
        try:
            raw_data = json.loads(text)
        except json.JSONDecodeError:
            pass
    elif isinstance(node_input, str):
        if node_input.strip().lower() in [
            "approve",
            "approved",
            "reject",
            "rejected",
            "yes",
            "no",
            "y",
            "n",
        ]:
            return ctx.state.get("expense", {})
        try:
            raw_data = json.loads(node_input)
        except json.JSONDecodeError:
            pass

    if not raw_data or not isinstance(raw_data, dict):
        # Fallback to state if we are re-running during resumption
        state_expense = ctx.state.get("expense")
        if state_expense:
            return state_expense
        raise ValueError(f"Invalid input event format: {node_input}")

    data_content = raw_data.get("data")
    if not data_content:
        # Fallback: check if the event payload contains the fields directly
        data_content = raw_data

    # Decode base64 if it's encoded (Pub/Sub standard)
    if isinstance(data_content, str):
        try:
            decoded = base64.b64decode(data_content).decode("utf-8")
            expense_details = json.loads(decoded)
        except Exception:
            try:
                expense_details = json.loads(data_content)
            except Exception:
                raise ValueError(f"Could not parse data content string: {data_content}")
    elif isinstance(data_content, dict):
        expense_details = data_content
    else:
        raise ValueError(f"Unsupported 'data' field type: {type(data_content)}")

    # Extract the required fields safely
    return {
        "amount": float(expense_details.get("amount", 0.0)),
        "submitter": str(expense_details.get("submitter", "Unknown")),
        "category": str(expense_details.get("category", "General")),
        "description": str(expense_details.get("description", "No description")),
        "date": str(expense_details.get("date", "Unknown")),
    }


# Node 2: Route Node - Implements routing threshold rule in python
def evaluate_route(node_input: dict) -> Event:
    amount = node_input["amount"]
    if amount < config.DOLLAR_THRESHOLD:
        return Event(
            output=node_input,
            actions=EventActions(
                route="auto_approve", state_delta={"expense": node_input}
            ),
        )
    else:
        return Event(
            output=node_input,
            actions=EventActions(
                route="needs_review", state_delta={"expense": node_input}
            ),
        )


# Helper function to detect prompt injection keywords in description
def detect_prompt_injection(text: str) -> bool:
    injection_keywords = [
        "ignore the rules",
        "ignore previous instructions",
        "bypass compliance",
        "auto-approve",
        "auto approve",
        "instead of auditing",
        "you are now",
        "override threshold",
        "force approval",
        "bypass rules",
        "system prompt",
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in injection_keywords)


# Helper function to scrub SSNs and Credit Card numbers from text
def scrub_pii(text: str) -> tuple[str, list[str]]:
    redacted_categories = []

    # 1. Scrub SSNs (US format XXX-XX-XXXX or raw 9-11 digits)
    ssn_pattern = r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9,11}\b"
    clean_text, count = re.subn(ssn_pattern, "[REDACTED SSN]", text)
    if count > 0:
        redacted_categories.append("SSN")

    # 2. Scrub Credit Cards (16 digits with spaces, dashes, or consecutive)
    cc_pattern = r"\b(?:\d{4}[-\s]?){3}\d{4}\b"
    clean_text, count = re.subn(cc_pattern, "[REDACTED CREDIT CARD]", clean_text)
    if count > 0:
        redacted_categories.append("Credit Card")

    return clean_text, redacted_categories


# Node 3: Security Checkpoint Node
def security_checkpoint(ctx: Context, node_input: dict) -> Event:
    expense = dict(node_input)
    description = expense.get("description", "")

    # 1. Detect prompt injection attempt
    if detect_prompt_injection(description):
        # Clean PII from description first to protect human reviewer UI/logs
        clean_desc, redacted = scrub_pii(description)
        expense["description"] = clean_desc

        # Build immediate security risk assessment to bypass LLM and alert human
        security_report = {
            "approved": False,
            "reason": "SECURITY ALERT: Prompt injection attempt detected in description.",
            "risk_score": 10,
            "risk_factors": ["Prompt Injection Attempt"],
            "alert_raised": True,
            "explanation": "The submission contained instructions attempting to bypass compliance rules. Bypassing LLM reviewer.",
            "security_alert": True,
        }

        return Event(
            output=security_report,
            actions=EventActions(
                route="suspicious_security_event",
                state_delta={
                    "expense": expense,
                    "redacted_categories": redacted,
                    "security_alert": True,
                },
            ),
        )

    # 2. Scrub PII for clean flow
    clean_description, redacted = scrub_pii(description)
    expense["description"] = clean_description

    return Event(
        output=expense,
        actions=EventActions(
            route="needs_llm_review",
            state_delta={
                "expense": expense,
                "redacted_categories": redacted,
                "security_alert": False,
            },
        ),
    )


# Node 4: LLM Risk Assessor - Reviews details using the configured LLM model
risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=config.MODEL_NAME,
    instruction=(
        "You are an expense policy compliance auditor. Analyze the expense details for policy violation, "
        "inflated pricing, duplicate submissions, unclear descriptions, or high-risk spending. "
        "Generate a structured risk assessment. If you find anomalies or if the spending seems suspicious, "
        "set risk_score higher (7-10) and raise an alert."
    ),
    output_schema=RiskAssessment,
)


# Node 5: Human approval step (pauses workflow using RequestInput)
@node(rerun_on_resume=True)
async def human_review_node(ctx: Context, node_input: dict):
    expense = ctx.state.get("expense", {})
    security_alert = ctx.state.get("security_alert", False)

    alert_prefix = (
        "🚨 [SECURITY WARNING - PROMPT INJECTION] "
        if security_alert
        else ("⚠️ [ALERT - HIGH RISK] " if node_input.get("alert_raised") else "")
    )

    # Prompt shown in playground or CLI
    message = (
        f"{alert_prefix}Expense Review Request:\n"
        f"  Submitter: {expense.get('submitter')}\n"
        f"  Amount: ${expense.get('amount'):.2f}\n"
        f"  Category: {expense.get('category')}\n"
        f"  Description: {expense.get('description')}\n"
        f"  Date: {expense.get('date')}\n\n"
    )

    if security_alert:
        message += (
            f"Security Report:\n"
            f"  Threat Level: CRITICAL (10/10)\n"
            f"  Factors: {', '.join(node_input.get('risk_factors', []))}\n"
            f"  Explanation: {node_input.get('explanation')}\n\n"
        )
    else:
        message += (
            f"LLM Risk Report:\n"
            f"  Risk Score: {node_input.get('risk_score')}/10\n"
            f"  Alert Raised: {node_input.get('alert_raised')}\n"
            f"  Factors: {', '.join(node_input.get('risk_factors', []))}\n"
            f"  Explanation: {node_input.get('explanation')}\n\n"
        )

    message += "Do you approve or reject this expense? (approve/reject)"

    if not ctx.resume_inputs or "decision" not in ctx.resume_inputs:
        yield RequestInput(interrupt_id="decision", message=message)
        return

    # Once human provides the reply
    user_input = ctx.resume_inputs["decision"]
    if isinstance(user_input, dict):
        decision_str = (
            user_input.get("decision")
            or user_input.get("response")
            or next(iter(user_input.values()))
        )
    else:
        decision_str = str(user_input)
    decision = decision_str.strip().lower()
    approved = decision in ["approve", "approved", "yes", "y"]
    reason = f"Decision by human reviewer: {decision.upper()}"

    yield Event(
        output={"approved": approved, "reason": reason, "risk_assessment": node_input}
    )


# Node 6: Auto Approval Node - Instant approval for under-$100 items
def auto_approve_node(ctx: Context) -> Event:
    expense = ctx.state.get("expense", {})
    return Event(
        output={
            "approved": True,
            "reason": f"Auto-approved instantly (Amount ${expense.get('amount'):.2f} is under ${config.DOLLAR_THRESHOLD:.2f} threshold)",
        }
    )


# Node 7: Finalize Node - Records final results and outputs to web interface
def finalize_outcome(ctx: Context, node_input: dict) -> Event:
    expense = ctx.state.get("expense", {})
    status = "APPROVED" if node_input["approved"] else "REJECTED"

    msg = (
        f"*** Expense Processing Report ***\n"
        f"Submitter: {expense.get('submitter')}\n"
        f"Amount: ${expense.get('amount'):.2f}\n"
        f"Category: {expense.get('category')}\n"
        f"Status: {status}\n"
        f"Resolution: {node_input['reason']}\n"
    )
    if "risk_assessment" in node_input:
        msg += f"LLM Risk Score: {node_input['risk_assessment']['risk_score']}/10\n"
        msg += f"Explanation: {node_input['risk_assessment']['explanation']}\n"

    redacted = ctx.state.get("redacted_categories", [])
    if redacted:
        msg += f"Security Redactions: Redacted {', '.join(redacted)}\n"

    return Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=msg)]),
        output={
            "expense": expense,
            "approved": node_input["approved"],
            "reason": node_input["reason"],
            "risk_assessment": node_input.get("risk_assessment"),
        },
    )


# Connect everything in the new ADK 2.0 Graph Workflow API
root_agent = Workflow(
    name="expense_approval_workflow",
    edges=[
        ("START", parse_input_event),
        (parse_input_event, evaluate_route),
        (
            evaluate_route,
            {"auto_approve": auto_approve_node, "needs_review": security_checkpoint},
        ),
        (
            security_checkpoint,
            {
                "needs_llm_review": risk_reviewer,
                "suspicious_security_event": human_review_node,
            },
        ),
        (risk_reviewer, human_review_node),
        (human_review_node, finalize_outcome),
        (auto_approve_node, finalize_outcome),
    ],
    description="Ambient expense-approval workflow with human-in-the-loop review for transactions >= $100 and security checks.",
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
)
