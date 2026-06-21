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

from unittest.mock import MagicMock

import google.auth
import google.cloud.logging
import vertexai

# Mock google.auth.default to prevent DefaultCredentialsError during test collection
google.auth.default = lambda *args, **kwargs: (MagicMock(), "mock-project-id")

# Mock vertexai init to prevent trying to connect to Google Cloud in tests
vertexai.init = lambda *args, **kwargs: None


# Mock google.cloud.logging to prevent PermissionDenied errors during feedback logging tests
class MockLoggingClient:
    def __init__(self, *args, **kwargs):
        pass

    def logger(self, *args, **kwargs):
        return MagicMock()


google.cloud.logging.Client = MockLoggingClient
