"""Token budget management for controlling and monitoring agent token usage.

This module provides a hook-based system for tracking token consumption across
agent invocations, enforcing budget limits, and providing usage callbacks for
cost monitoring and alerting.

The TokenBudgetManager integrates with the agent's hook system to intercept
model calls and track token usage in real-time, allowing for:

- Hard limits that stop execution when exceeded
- Soft limits that trigger warnings/callbacks
- Per-invocation and cumulative tracking
- Usage statistics and reporting
- Cost estimation based on configurable rates

Example Usage:
    ```python
    from strands import Agent
    from strands.hooks.token_budget_manager import TokenBudgetManager

    # Create a budget manager with limits
    budget = TokenBudgetManager(
        max_tokens_per_invocation=10000,
        max_total_tokens=100000,
        warn_threshold_percent=80.0,
        on_budget_warning=lambda usage: print(f"Warning: {usage.percent_used:.1f}% used"),
        on_budget_exceeded=lambda usage: print(f"Budget exceeded!"),
    )

    agent = Agent(hooks=[budget])
    result = agent("Hello!")

    # Check usage statistics
    print(f"Total tokens used: {budget.total_tokens_used}")
    print(f"Invocations: {budget.invocation_count}")
    ```
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Optional

from ..hooks.events import AfterInvocationEvent, AfterModelCallEvent, BeforeInvocationEvent
from ..hooks.registry import HookProvider, HookRegistry

if TYPE_CHECKING:
    from ..agent.agent import Agent

logger = logging.getLogger(__name__)


class BudgetAction(Enum):
    """Action to take when a budget limit is reached."""

    CONTINUE = "continue"
    WARN = "warn"
    STOP = "stop"


@dataclass
class TokenUsageSnapshot:
    """Snapshot of token usage at a point in time.

    Attributes:
        input_tokens: Total input tokens consumed.
        output_tokens: Total output tokens consumed.
        total_tokens: Sum of input and output tokens.
        cache_read_tokens: Tokens read from cache (if applicable).
        cache_write_tokens: Tokens written to cache (if applicable).
        invocation_count: Number of agent invocations tracked.
        timestamp: Unix timestamp when snapshot was taken.
        percent_used: Percentage of budget used (if budget limit set).
        budget_limit: The configured budget limit (if any).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    invocation_count: int = 0
    timestamp: float = field(default_factory=time.time)
    percent_used: float = 0.0
    budget_limit: Optional[int] = None
    current_invocation_tokens: int = 0


@dataclass
class InvocationUsage:
    """Token usage for a single agent invocation.

    Attributes:
        input_tokens: Input tokens for this invocation.
        output_tokens: Output tokens for this invocation.
        total_tokens: Total tokens for this invocation.
        model_calls: Number of model calls in this invocation.
        start_time: Unix timestamp when invocation started.
        end_time: Unix timestamp when invocation ended (None if ongoing).
        duration_seconds: Duration in seconds (None if ongoing).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    model_calls: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_seconds: Optional[float] = None


class TokenBudgetExceededError(Exception):
    """Raised when the token budget has been exceeded.

    Attributes:
        usage: The usage snapshot at the time the budget was exceeded.
        limit_type: Whether this was a per-invocation or total limit.
        limit_value: The limit that was exceeded.
        actual_value: The actual token count that exceeded the limit.
    """

    def __init__(
        self,
        message: str,
        usage: TokenUsageSnapshot,
        limit_type: str,
        limit_value: int,
        actual_value: int,
    ):
        super().__init__(message)
        self.usage = usage
        self.limit_type = limit_type
        self.limit_value = limit_value
        self.actual_value = actual_value


UsageCallback = Callable[[TokenUsageSnapshot], None]
BudgetExceededCallback = Callable[[TokenUsageSnapshot], BudgetAction]


class TokenBudgetManager(HookProvider):
    """Manages and enforces token usage budgets for agent invocations.

    This hook provider tracks token consumption across agent invocations and
    can enforce hard limits, soft limits, and provide usage callbacks. It
    integrates with the agent's event loop to track usage in real-time.

    Thread Safety:
        This class is thread-safe. All state modifications are protected by
        a lock, allowing safe use with concurrent agent invocations (when
        the agent is configured for unsafe_reentrant mode).

    Attributes:
        max_tokens_per_invocation: Maximum tokens allowed per single invocation.
        max_total_tokens: Maximum cumulative tokens across all invocations.
        warn_threshold_percent: Percentage at which to trigger warning callbacks.
        on_budget_warning: Callback when warn_threshold_percent is reached.
        on_budget_exceeded: Callback when budget limit is reached (can return action).
        on_usage_update: Callback after each model call with current usage.

    Example:
        ```python
        budget = TokenBudgetManager(
            max_tokens_per_invocation=5000,
            max_total_tokens=50000,
            warn_threshold_percent=75.0,
        )

        agent = Agent(hooks=[budget])

        # Use the agent
        result = agent("Process this data")

        # Check remaining budget
        remaining = budget.get_remaining_budget()
        print(f"Remaining tokens: {remaining}")
        ```
    """

    def __init__(
        self,
        max_tokens_per_invocation: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
        warn_threshold_percent: float = 80.0,
        on_budget_warning: Optional[UsageCallback] = None,
        on_budget_exceeded: Optional[BudgetExceededCallback] = None,
        on_usage_update: Optional[UsageCallback] = None,
        strict_enforcement: bool = True,
    ):
        """Initialize the TokenBudgetManager.

        Args:
            max_tokens_per_invocation: Maximum tokens allowed in a single invocation.
                None means no per-invocation limit. If exceeded and strict_enforcement
                is True, raises TokenBudgetExceededError.
            max_total_tokens: Maximum cumulative tokens across all invocations.
                None means no total limit. If exceeded and strict_enforcement
                is True, raises TokenBudgetExceededError.
            warn_threshold_percent: Percentage of budget at which to trigger
                the on_budget_warning callback. Value between 0 and 100.
            on_budget_warning: Callback invoked when usage reaches warn_threshold_percent.
                Called at most once per threshold crossing.
            on_budget_exceeded: Callback invoked when a budget limit is reached.
                Can return BudgetAction.CONTINUE to allow execution to proceed,
                BudgetAction.WARN to log a warning, or BudgetAction.STOP to raise
                an error. If None, defaults to STOP when strict_enforcement is True.
            on_usage_update: Callback invoked after each model call with current usage.
                Useful for real-time monitoring dashboards.
            strict_enforcement: If True (default), raises TokenBudgetExceededError
                when limits are exceeded. If False, only logs warnings and calls
                callbacks without stopping execution.

        Raises:
            ValueError: If warn_threshold_percent is not between 0 and 100.
            ValueError: If max_tokens_per_invocation is negative.
            ValueError: If max_total_tokens is negative.
        """
        if warn_threshold_percent < 0.0 or warn_threshold_percent > 100.0:
            raise ValueError(
                f"warn_threshold_percent must be between 0 and 100, got {warn_threshold_percent}"
            )
        if max_tokens_per_invocation is not None and max_tokens_per_invocation < 0:
            raise ValueError(
                f"max_tokens_per_invocation must be non-negative, got {max_tokens_per_invocation}"
            )
        if max_total_tokens is not None and max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be non-negative, got {max_total_tokens}")

        self._max_tokens_per_invocation = max_tokens_per_invocation
        self._max_total_tokens = max_total_tokens
        self._warn_threshold_percent = warn_threshold_percent
        self._on_budget_warning = on_budget_warning
        self._on_budget_exceeded = on_budget_exceeded
        self._on_usage_update = on_usage_update
        self._strict_enforcement = strict_enforcement

        self._lock = threading.RLock()
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._total_cache_read_tokens = 0
        self._total_cache_write_tokens = 0
        self._invocation_count = 0
        self._warning_triggered = False
        self._invocation_history: list[InvocationUsage] = []
        self._current_invocation: Optional[InvocationUsage] = None

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        """Register hook callbacks with the agent's hook registry.

        Args:
            registry: The hook registry to register callbacks with.
            **kwargs: Additional keyword arguments (unused).
        """
        registry.add_callback(BeforeInvocationEvent, self._on_before_invocation)
        registry.add_callback(AfterModelCallEvent, self._on_after_model_call)
        registry.add_callback(AfterInvocationEvent, self._on_after_invocation)

    def _on_before_invocation(self, event: BeforeInvocationEvent) -> None:
        """Handle the start of a new agent invocation.

        Args:
            event: The before invocation event.
        """
        with self._lock:
            self._current_invocation = InvocationUsage(start_time=time.time())
            self._invocation_count += 1

            if self._max_total_tokens is not None:
                current_total = self._total_input_tokens + self._total_output_tokens
                if current_total >= self._max_total_tokens:
                    self._handle_budget_exceeded(
                        agent=event.agent,
                        limit_type="total",
                        limit_value=self._max_total_tokens,
                        actual_value=current_total,
                    )

    def _on_after_model_call(self, event: AfterModelCallEvent) -> None:
        """Handle the completion of a model call, tracking token usage.

        Args:
            event: The after model call event.
        """
        if event.stop_response is None:
            return

        agent: "Agent" = event.invocation_state.get("agent")  # type: ignore
        if agent is None:
            logger.warning("TokenBudgetManager: agent not found in invocation_state")
            return

        latest_invocation = agent.event_loop_metrics.latest_agent_invocation
        if latest_invocation is None or not latest_invocation.cycles:
            return

        current_cycle = latest_invocation.cycles[-1]
        cycle_usage = current_cycle.usage

        input_tokens = cycle_usage.get("inputTokens", 0)
        output_tokens = cycle_usage.get("outputTokens", 0)
        cache_read = cycle_usage.get("cacheReadInputTokens", 0)
        cache_write = cycle_usage.get("cacheWriteInputTokens", 0)

        with self._lock:
            if self._current_invocation is not None:
                invocation_input_before = self._current_invocation.input_tokens
                invocation_output_before = self._current_invocation.output_tokens

                delta_input = max(0, input_tokens - invocation_input_before)
                delta_output = max(0, output_tokens - invocation_output_before)

                if delta_input > 0 or delta_output > 0:
                    self._current_invocation.input_tokens = input_tokens
                    self._current_invocation.output_tokens = output_tokens
                    self._current_invocation.total_tokens = input_tokens + output_tokens
                    self._current_invocation.model_calls += 1

                    self._total_input_tokens += delta_input
                    self._total_output_tokens += delta_output
                    self._total_cache_read_tokens += cache_read
                    self._total_cache_write_tokens += cache_write

            snapshot = self._create_snapshot()

        self._check_warnings_and_limits(agent, snapshot)

        if self._on_usage_update is not None:
            try:
                self._on_usage_update(snapshot)
            except Exception as e:
                logger.error("Error in on_usage_update callback: %s", e)

    def _on_after_invocation(self, event: AfterInvocationEvent) -> None:
        """Handle the completion of an agent invocation.

        Args:
            event: The after invocation event.
        """
        with self._lock:
            if self._current_invocation is not None:
                end_time = time.time()
                self._current_invocation.end_time = end_time
                self._current_invocation.duration_seconds = (
                    end_time - self._current_invocation.start_time
                )
                self._invocation_history.append(self._current_invocation)
                self._current_invocation = None

    def _create_snapshot(self) -> TokenUsageSnapshot:
        """Create a snapshot of current usage (must be called with lock held).

        Returns:
            Current token usage snapshot.
        """
        total = self._total_input_tokens + self._total_output_tokens
        current_invocation_tokens = 0
        if self._current_invocation is not None:
            current_invocation_tokens = self._current_invocation.total_tokens

        percent_used = 0.0
        budget_limit = self._max_total_tokens
        if self._max_total_tokens is not None and self._max_total_tokens > 0:
            percent_used = (total / self._max_total_tokens) * 100.0

        return TokenUsageSnapshot(
            input_tokens=self._total_input_tokens,
            output_tokens=self._total_output_tokens,
            total_tokens=total,
            cache_read_tokens=self._total_cache_read_tokens,
            cache_write_tokens=self._total_cache_write_tokens,
            invocation_count=self._invocation_count,
            timestamp=time.time(),
            percent_used=min(percent_used, 100.0),
            budget_limit=budget_limit,
            current_invocation_tokens=current_invocation_tokens,
        )

    def _check_warnings_and_limits(self, agent: "Agent", snapshot: TokenUsageSnapshot) -> None:
        """Check if warnings or limits have been triggered.

        Args:
            agent: The agent being monitored.
            snapshot: Current usage snapshot.
        """
        with self._lock:
            if self._max_tokens_per_invocation is not None:
                if snapshot.current_invocation_tokens > self._max_tokens_per_invocation:
                    self._handle_budget_exceeded(
                        agent=agent,
                        limit_type="per_invocation",
                        limit_value=self._max_tokens_per_invocation,
                        actual_value=snapshot.current_invocation_tokens,
                    )

            if self._max_total_tokens is not None:
                if snapshot.total_tokens > self._max_total_tokens:
                    self._handle_budget_exceeded(
                        agent=agent,
                        limit_type="total",
                        limit_value=self._max_total_tokens,
                        actual_value=snapshot.total_tokens,
                    )

            if (
                not self._warning_triggered
                and self._max_total_tokens is not None
                and snapshot.percent_used >= self._warn_threshold_percent
            ):
                self._warning_triggered = True
                if self._on_budget_warning is not None:
                    try:
                        self._on_budget_warning(snapshot)
                    except Exception as e:
                        logger.error("Error in on_budget_warning callback: %s", e)

    def _handle_budget_exceeded(
        self,
        agent: "Agent",
        limit_type: str,
        limit_value: int,
        actual_value: int,
    ) -> None:
        """Handle a budget limit being exceeded.

        Args:
            agent: The agent that exceeded the budget.
            limit_type: Type of limit exceeded ("per_invocation" or "total").
            limit_value: The configured limit value.
            actual_value: The actual value that exceeded the limit.

        Raises:
            TokenBudgetExceededError: If strict enforcement is enabled and
                the callback returns STOP or is not provided.
        """
        snapshot = self._create_snapshot()
        action = BudgetAction.STOP if self._strict_enforcement else BudgetAction.WARN

        if self._on_budget_exceeded is not None:
            try:
                callback_action = self._on_budget_exceeded(snapshot)
                if callback_action is not None:
                    action = callback_action
            except Exception as e:
                logger.error("Error in on_budget_exceeded callback: %s", e)

        if action == BudgetAction.STOP:
            message = (
                f"Token budget exceeded: {limit_type} limit of {limit_value} "
                f"exceeded with {actual_value} tokens"
            )
            raise TokenBudgetExceededError(
                message=message,
                usage=snapshot,
                limit_type=limit_type,
                limit_value=limit_value,
                actual_value=actual_value,
            )
        elif action == BudgetAction.WARN:
            logger.warning(
                "Token budget warning: %s limit of %d exceeded with %d tokens",
                limit_type,
                limit_value,
                actual_value,
            )

    @property
    def total_tokens_used(self) -> int:
        """Get the total number of tokens used across all invocations.

        Returns:
            Total token count (input + output).
        """
        with self._lock:
            return self._total_input_tokens + self._total_output_tokens

    @property
    def total_input_tokens(self) -> int:
        """Get the total number of input tokens used.

        Returns:
            Total input token count.
        """
        with self._lock:
            return self._total_input_tokens

    @property
    def total_output_tokens(self) -> int:
        """Get the total number of output tokens used.

        Returns:
            Total output token count.
        """
        with self._lock:
            return self._total_output_tokens

    @property
    def invocation_count(self) -> int:
        """Get the number of agent invocations tracked.

        Returns:
            Number of invocations.
        """
        with self._lock:
            return self._invocation_count

    def get_remaining_budget(self) -> Optional[int]:
        """Get the remaining token budget.

        Returns:
            Remaining tokens if a total limit is set, None otherwise.
        """
        with self._lock:
            if self._max_total_tokens is None:
                return None
            return max(0, self._max_total_tokens - self.total_tokens_used)

    def get_usage_snapshot(self) -> TokenUsageSnapshot:
        """Get a snapshot of current token usage.

        Returns:
            Current usage snapshot with all statistics.
        """
        with self._lock:
            return self._create_snapshot()

    def get_invocation_history(self) -> list[InvocationUsage]:
        """Get the history of all tracked invocations.

        Returns:
            List of InvocationUsage objects, one per completed invocation.
            Note: Returns a copy to prevent external modification.
        """
        with self._lock:
            return list(self._invocation_history)

    def reset(self) -> None:
        """Reset all usage statistics to zero.

        This clears all tracked token usage, invocation counts, and history.
        Useful for starting a new session or budget period.
        """
        with self._lock:
            self._total_input_tokens = 0
            self._total_output_tokens = 0
            self._total_cache_read_tokens = 0
            self._total_cache_write_tokens = 0
            self._invocation_count = 0
            self._warning_triggered = False
            self._invocation_history.clear()
            self._current_invocation = None
            logger.info("TokenBudgetManager usage statistics reset")

    def get_state(self) -> dict[str, Any]:
        """Get the current state for persistence.

        Returns:
            Dictionary containing all state necessary for restoration.
        """
        with self._lock:
            history_data = []
            for inv in self._invocation_history:
                history_data.append({
                    "input_tokens": inv.input_tokens,
                    "output_tokens": inv.output_tokens,
                    "total_tokens": inv.total_tokens,
                    "model_calls": inv.model_calls,
                    "start_time": inv.start_time,
                    "end_time": inv.end_time,
                    "duration_seconds": inv.duration_seconds,
                })

            return {
                "__name__": self.__class__.__name__,
                "total_input_tokens": self._total_input_tokens,
                "total_output_tokens": self._total_output_tokens,
                "total_cache_read_tokens": self._total_cache_read_tokens,
                "total_cache_write_tokens": self._total_cache_write_tokens,
                "invocation_count": self._invocation_count,
                "warning_triggered": self._warning_triggered,
                "invocation_history": history_data,
            }

    def restore_from_state(self, state: dict[str, Any]) -> None:
        """Restore state from a previously saved state dictionary.

        Args:
            state: State dictionary from get_state().

        Raises:
            ValueError: If state is invalid or from a different class.
        """
        if not isinstance(state, dict):
            raise ValueError("State must be a dictionary")
        if state.get("__name__") != self.__class__.__name__:
            raise ValueError(
                f"Invalid state: expected {self.__class__.__name__}, "
                f"got {state.get('__name__')}"
            )

        with self._lock:
            self._total_input_tokens = state.get("total_input_tokens", 0)
            self._total_output_tokens = state.get("total_output_tokens", 0)
            self._total_cache_read_tokens = state.get("total_cache_read_tokens", 0)
            self._total_cache_write_tokens = state.get("total_cache_write_tokens", 0)
            self._invocation_count = state.get("invocation_count", 0)
            self._warning_triggered = state.get("warning_triggered", False)

            self._invocation_history.clear()
            for inv_data in state.get("invocation_history", []):
                self._invocation_history.append(InvocationUsage(
                    input_tokens=inv_data.get("input_tokens", 0),
                    output_tokens=inv_data.get("output_tokens", 0),
                    total_tokens=inv_data.get("total_tokens", 0),
                    model_calls=inv_data.get("model_calls", 0),
                    start_time=inv_data.get("start_time", 0.0),
                    end_time=inv_data.get("end_time"),
                    duration_seconds=inv_data.get("duration_seconds"),
                ))

    def estimate_cost(
        self,
        input_token_price: float = 0.0,
        output_token_price: float = 0.0,
        cache_read_price: float = 0.0,
        cache_write_price: float = 0.0,
    ) -> float:
        """Estimate the cost of token usage based on provided prices.

        All prices should be in the same currency unit (e.g., USD per 1000 tokens).

        Args:
            input_token_price: Price per 1000 input tokens.
            output_token_price: Price per 1000 output tokens.
            cache_read_price: Price per 1000 cache read tokens.
            cache_write_price: Price per 1000 cache write tokens.

        Returns:
            Estimated cost in the same currency unit as the prices.
        """
        with self._lock:
            input_cost = (self._total_input_tokens / 1000.0) * input_token_price
            output_cost = (self._total_output_tokens / 1000.0) * output_token_price
            cache_read_cost = (self._total_cache_read_tokens / 1000.0) * cache_read_price
            cache_write_cost = (self._total_cache_write_tokens / 1000.0) * cache_write_price
            return input_cost + output_cost + cache_read_cost + cache_write_cost

    def __repr__(self) -> str:
        """Return a string representation of the manager's state."""
        with self._lock:
            parts = [f"TokenBudgetManager("]
            parts.append(f"total_used={self.total_tokens_used}")
            if self._max_total_tokens is not None:
                remaining = self.get_remaining_budget()
                parts.append(f", limit={self._max_total_tokens}")
                parts.append(f", remaining={remaining}")
            if self._max_tokens_per_invocation is not None:
                parts.append(f", per_invocation_limit={self._max_tokens_per_invocation}")
            parts.append(f", invocations={self._invocation_count}")
            parts.append(")")
            return "".join(parts)
