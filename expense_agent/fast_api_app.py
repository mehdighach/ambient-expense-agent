# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os

import uvicorn
from google.adk.cli.fast_api import get_fast_api_app
from starlette.requests import Request

# Configure standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("expense_approval_web_service")

# The ADK needs the project root as agents_dir so it discovers
# expense_agent/ as an agent package.
AGENTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

logger.info(f"Starting web server from agents directory: {AGENTS_DIR}")

# Create the FastAPI app with Pub/Sub trigger source enabled
# Set otel_to_cloud=False as requested in the checklist
app = get_fast_api_app(
    agents_dir=AGENTS_DIR,
    web=True,
    trigger_sources=["pubsub"],
    otel_to_cloud=False,
)


@app.middleware("http")
async def normalize_pubsub_subscription(request: Request, call_next):
    """Normalize fully-qualified subscription paths down to short names.

    Pub/Sub sends: projects/PROJECT_ID/subscriptions/NAME.
    We normalize it to NAME so the session record user_id is clean.
    """
    if request.url.path.endswith("/trigger/pubsub") and request.method == "POST":
        body = await request.body()
        try:
            data = json.loads(body)
            sub = data.get("subscription", "")
            if "/" in sub:
                short_sub = sub.rsplit("/", 1)[-1]
                logger.info(
                    f"Normalizing Pub/Sub subscription name: {sub} -> {short_sub}"
                )
                data["subscription"] = short_sub
                request._body = json.dumps(data).encode()
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse Pub/Sub trigger body: {e}")
            pass
    return await call_next(request)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    logger.info(f"Serving FastAPI server on port {port}")
    uvicorn.run(
        "expense_agent.fast_api_app:app", host="0.0.0.0", port=port, reload=True
    )
