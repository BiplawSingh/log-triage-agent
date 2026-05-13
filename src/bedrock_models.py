"""Shared Bedrock foundation/inference model IDs used by agent + reporting."""

import os

# invoke_model (report structuring, etc.). Claude 4.x typically needs an inference profile ID, not bare foundation ID.
_DEFAULT_CHAT_PROFILE = "us.anthropic.claude-sonnet-4-6"
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", _DEFAULT_CHAT_PROFILE)

# InvokeInlineAgent: same constraint; override with BEDROCK_INLINE_AGENT_MODEL_ID if you use a different profile.
INLINE_AGENT_MODEL_ID = os.environ.get("BEDROCK_INLINE_AGENT_MODEL_ID", MODEL_ID)