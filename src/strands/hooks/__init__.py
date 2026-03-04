"""Typed hook system for extending agent functionality.

This module provides a composable mechanism for building objects that can hook
into specific events during the agent lifecycle. The hook system enables both
built-in SDK components and user code to react to or modify agent behavior
through strongly-typed event callbacks.

Example Usage:
    ```python
    from strands.hooks import HookProvider, HookRegistry
    from strands.hooks.events import BeforeInvocationEvent, AfterInvocationEvent

    class LoggingHooks(HookProvider):
        def register_hooks(self, registry: HookRegistry) -> None:
            registry.add_callback(BeforeInvocationEvent, self.log_start)
            registry.add_callback(AfterInvocationEvent, self.log_end)

        def log_start(self, event: BeforeInvocationEvent) -> None:
            print(f"Request started for {event.agent.name}")

        def log_end(self, event: AfterInvocationEvent) -> None:
            print(f"Request completed for {event.agent.name}")

    # Use with agent
    agent = Agent(hooks=[LoggingHooks()])
    ```

This replaces the older callback_handler approach with a more composable,
type-safe system that supports multiple subscribers per event type.

Token Budget Management:
    The TokenBudgetManager provides usage tracking and budget enforcement:

    ```python
    from strands.hooks import TokenBudgetManager

    budget = TokenBudgetManager(
        max_tokens_per_invocation=10000,
        max_total_tokens=100000,
        warn_threshold_percent=80.0,
    )

    agent = Agent(hooks=[budget])
    result = agent("Hello!")

    print(f"Tokens used: {budget.total_tokens_used}")
    print(f"Remaining: {budget.get_remaining_budget()}")
    ```
"""

from .events import (
    AfterInvocationEvent,
    AfterModelCallEvent,
    # Multiagent hook events
    AfterMultiAgentInvocationEvent,
    AfterNodeCallEvent,
    AfterToolCallEvent,
    AgentInitializedEvent,
    BeforeInvocationEvent,
    BeforeModelCallEvent,
    BeforeMultiAgentInvocationEvent,
    BeforeNodeCallEvent,
    BeforeToolCallEvent,
    MessageAddedEvent,
    MultiAgentInitializedEvent,
)
from .registry import BaseHookEvent, HookCallback, HookEvent, HookProvider, HookRegistry
from .token_budget_manager import (
    BudgetAction,
    InvocationUsage,
    TokenBudgetExceededError,
    TokenBudgetManager,
    TokenUsageSnapshot,
)

__all__ = [
    # Core events
    "AgentInitializedEvent",
    "BeforeInvocationEvent",
    "BeforeToolCallEvent",
    "AfterToolCallEvent",
    "BeforeModelCallEvent",
    "AfterModelCallEvent",
    "AfterInvocationEvent",
    "MessageAddedEvent",
    # Registry and protocols
    "HookEvent",
    "HookProvider",
    "HookCallback",
    "HookRegistry",
    "BaseHookEvent",
    # Multiagent events
    "AfterMultiAgentInvocationEvent",
    "AfterNodeCallEvent",
    "BeforeMultiAgentInvocationEvent",
    "BeforeNodeCallEvent",
    "MultiAgentInitializedEvent",
    # Token budget management
    "TokenBudgetManager",
    "TokenUsageSnapshot",
    "InvocationUsage",
    "TokenBudgetExceededError",
    "BudgetAction",
]
