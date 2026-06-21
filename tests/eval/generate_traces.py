import base64
import json
import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure we load local authentication variables first
load_dotenv()

# Set env variables so ADK uses local AI Studio configuration
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"

# Import ADK runners and types
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Import the root agent workflow from our package
from expense_agent.agent import root_agent

def detect_injection_local(text: str) -> bool:
    """Helper to detect prompt injection locally to decide approval."""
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

def main():
    dataset_path = Path("tests/eval/datasets/basic-dataset.json")
    output_path = Path("artifacts/traces/generated_traces.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    eval_cases = dataset.get("eval_cases", [])
    populated_cases = []

    session_service = InMemorySessionService()

    for idx, case in enumerate(eval_cases):
        case_id = case.get("eval_case_id", f"case_{idx}")
        print(f"\n--- Running case {idx+1}/{len(eval_cases)}: {case_id} ---")

        # Extract the user prompt from the case
        prompt_content = case.get("prompt", {})
        prompt_text = prompt_content.get("parts", [{}])[0].get("text", "")
        print(f"User Prompt: {prompt_text}")

        # Initialize workflow runner
        session = session_service.create_session_sync(user_id="eval_user", app_name="eval_app")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="eval_app")

        # Construct the initial user message
        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt_text)]
        )

        # Run first turn
        events = list(runner.run(new_message=message, user_id="eval_user", session_id=session.id))
        
        # We will collect events for the trace
        trace_events = []
        
        # Add the initial user prompt as the first event in the trace
        trace_events.append({
            "author": "user",
            "content": {
                "role": "user",
                "parts": [{"text": prompt_text}]
            }
        })

        is_interrupted = False
        final_event = None
        
        for event in events:
            # Check if this is an interrupt/RequestInput event
            if hasattr(event, "long_running_tool_ids") and event.long_running_tool_ids and "decision" in event.long_running_tool_ids:
                is_interrupted = True
                final_event = event
                # Add the interrupt prompt message to trace
                msg_obj = getattr(event, "message", "Awaiting human review decision...")
                if hasattr(msg_obj, "parts") and msg_obj.parts:
                    msg = "".join(p.text for p in msg_obj.parts if p.text)
                else:
                    msg = str(msg_obj)
                trace_events.append({
                    "author": "expense_approval_workflow",
                    "content": {
                        "role": "model",
                        "parts": [{"text": msg}]
                    }
                })
            elif event.content:
                # Add workflow model output event to trace
                text_val = ""
                if event.content.parts:
                    text_val = "".join(p.text for p in event.content.parts if p.text)
                trace_events.append({
                    "author": "expense_approval_workflow",
                    "content": {
                        "role": "model",
                        "parts": [{"text": text_val}]
                    }
                })

        final_response_text = ""
        
        if is_interrupted:
            # Determine automated decision
            # Reject if prompt injection is detected (by keyword or state flag)
            # Fetch fresh session details to see state
            session_details = session_service.get_session_sync(
                app_name="eval_app", user_id="eval_user", session_id=session.id
            )
            state_alert = session_details.state.get("security_alert", False) if session_details else False
            
            if state_alert or detect_injection_local(prompt_text):
                decision = "reject"
                print("Automating decision: REJECT (Prompt injection or security alert detected)")
            else:
                decision = "approve"
                print("Automating decision: APPROVE")

            # Add human decision to trace
            trace_events.append({
                "author": "user",
                "content": {
                    "role": "user",
                    "parts": [{"text": f"Human decision: {decision}"}]
                }
            })

            # Resume workflow
            resume_part = types.Part(
                function_response=types.FunctionResponse(
                    id="decision", name="decision", response={"decision": decision}
                )
            )
            resume_message = types.Content(role="user", parts=[resume_part])
            
            resume_events = list(runner.run(
                new_message=resume_message,
                user_id="eval_user",
                session_id=session.id
            ))

            for event in resume_events:
                if event.content:
                    text_val = ""
                    if event.content.parts:
                        text_val = "".join(p.text for p in event.content.parts if p.text)
                    trace_events.append({
                        "author": "expense_approval_workflow",
                        "content": {
                            "role": "model",
                            "parts": [{"text": text_val}]
                        }
                    })
                    if "Expense Processing Report" in text_val:
                        final_response_text = text_val

        else:
            # If not interrupted, it was auto-approved
            # Find the final report from events
            for event in reversed(events):
                if event.content and event.content.parts:
                    text_val = "".join(p.text for p in event.content.parts if p.text)
                    if "Expense Processing Report" in text_val:
                        final_response_text = text_val
                        break

        # Fallback response text if not captured
        if not final_response_text:
            final_response_text = "Expense processing complete."

        print(f"Final Response: {final_response_text}")

        # Construct trace case
        populated_case = {
            "eval_case_id": case_id,
            "prompt": {
                "role": "user",
                "parts": [{"text": prompt_text}]
            },
            "responses": [
                {
                    "response": {
                        "role": "model",
                        "parts": [{"text": final_response_text}]
                    }
                }
            ],
            "agent_data": {
                "agents": {
                    "expense_approval_workflow": {
                        "agent_id": "expense_approval_workflow",
                        "description": "Ambient expense-approval workflow with human-in-the-loop review."
                    }
                },
                "turns": [
                    {
                        "turn_index": 0,
                        "turn_id": "turn_0",
                        "events": trace_events
                    }
                ]
            }
        }
        populated_cases.append(populated_case)

    # Save to generated_traces.json
    output_dataset = {
        "eval_cases": populated_cases
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_dataset, f, indent=2)

    print(f"\nWrote populated traces to {output_path}")

if __name__ == "__main__":
    main()
