"""Tests for TokenBudgetManager hook provider."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from strands.hooks.events import AfterInvocationEvent, AfterModelCallEvent, BeforeInvocationEvent
from strands.hooks.registry import HookProvider, HookRegistry
from strands.hooks.token_budget_manager import (
    BudgetAction,
    InvocationUsage,
    TokenBudgetExceededError,
    TokenBudgetManager,
    TokenUsageSnapshot,
)


class TestTokenBudgetManagerInit:
    """Tests for TokenBudgetManager initialization."""

    def test_default_initialization(self):
        """Test default initialization with no limits."""
        manager = TokenBudgetManager()

        assert manager._max_tokens_per_invocation is None
        assert manager._max_total_tokens is None
        assert manager._warn_threshold_percent == 80.0
        assert manager._strict_enforcement is True
        assert manager.total_tokens_used == 0
        assert manager.invocation_count == 0

    def test_initialization_with_limits(self):
        """Test initialization with token limits."""
        manager = TokenBudgetManager(
            max_tokens_per_invocation=5000,
            max_total_tokens=50000,
            warn_threshold_percent=75.0,
            strict_enforcement=False,
        )

        assert manager._max_tokens_per_invocation == 5000
        assert manager._max_total_tokens == 50000
        assert manager._warn_threshold_percent == 75.0
        assert manager._strict_enforcement is False

    def test_initialization_with_callbacks(self):
        """Test initialization with callback functions."""
        warning_callback = MagicMock()
        exceeded_callback = MagicMock()
        update_callback = MagicMock()

        manager = TokenBudgetManager(
            on_budget_warning=warning_callback,
            on_budget_exceeded=exceeded_callback,
            on_usage_update=update_callback,
        )

        assert manager._on_budget_warning is warning_callback
        assert manager._on_budget_exceeded is exceeded_callback
        assert manager._on_usage_update is update_callback

    def test_invalid_warn_threshold_too_low(self):
        """Test that negative warn threshold raises ValueError."""
        with pytest.raises(ValueError, match="warn_threshold_percent must be between 0 and 100"):
            TokenBudgetManager(warn_threshold_percent=-1.0)

    def test_invalid_warn_threshold_too_high(self):
        """Test that warn threshold over 100 raises ValueError."""
        with pytest.raises(ValueError, match="warn_threshold_percent must be between 0 and 100"):
            TokenBudgetManager(warn_threshold_percent=101.0)

    def test_invalid_negative_per_invocation_limit(self):
        """Test that negative per-invocation limit raises ValueError."""
        with pytest.raises(ValueError, match="max_tokens_per_invocation must be non-negative"):
            TokenBudgetManager(max_tokens_per_invocation=-100)

    def test_invalid_negative_total_limit(self):
        """Test that negative total limit raises ValueError."""
        with pytest.raises(ValueError, match="max_total_tokens must be non-negative"):
            TokenBudgetManager(max_total_tokens=-100)

    def test_zero_limits_are_valid(self):
        """Test that zero limits are accepted (immediate budget exceeded)."""
        manager = TokenBudgetManager(
            max_tokens_per_invocation=0,
            max_total_tokens=0,
        )
        assert manager._max_tokens_per_invocation == 0
        assert manager._max_total_tokens == 0

    def test_boundary_warn_threshold_values(self):
        """Test boundary values for warn threshold."""
        manager_zero = TokenBudgetManager(warn_threshold_percent=0.0)
        assert manager_zero._warn_threshold_percent == 0.0

        manager_hundred = TokenBudgetManager(warn_threshold_percent=100.0)
        assert manager_hundred._warn_threshold_percent == 100.0


class TestTokenBudgetManagerHookProvider:
    """Tests for HookProvider protocol implementation."""

    def test_implements_hook_provider(self):
        """Test that TokenBudgetManager implements HookProvider."""
        manager = TokenBudgetManager()
        assert isinstance(manager, HookProvider)

    def test_register_hooks(self):
        """Test that hooks are registered correctly."""
        manager = TokenBudgetManager()
        registry = HookRegistry()

        manager.register_hooks(registry)

        assert registry.has_callbacks()


class TestTokenUsageTracking:
    """Tests for token usage tracking functionality."""

    @pytest.fixture
    def manager(self):
        """Create a TokenBudgetManager for testing."""
        return TokenBudgetManager(max_total_tokens=100000)

    @pytest.fixture
    def mock_agent(self):
        """Create a mock agent for testing."""
        agent = MagicMock()
        agent.event_loop_metrics = MagicMock()
        agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        agent.event_loop_metrics.latest_agent_invocation.cycles = []
        return agent

    def test_before_invocation_increments_count(self, manager, mock_agent):
        """Test that invocation count increases on before_invocation."""
        registry = HookRegistry()
        manager.register_hooks(registry)

        event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(event)

        assert manager.invocation_count == 1

    def test_multiple_invocations_tracked(self, manager, mock_agent):
        """Test that multiple invocations are tracked correctly."""
        registry = HookRegistry()
        manager.register_hooks(registry)

        for i in range(5):
            before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
            registry.invoke_callbacks(before_event)

            after_event = AfterInvocationEvent(agent=mock_agent, invocation_state={})
            registry.invoke_callbacks(after_event)

        assert manager.invocation_count == 5
        assert len(manager.get_invocation_history()) == 5

    def test_after_model_call_tracks_tokens(self, manager, mock_agent):
        """Test that token usage is tracked after model calls."""
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_cycle = MagicMock()
        mock_cycle.usage = {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
        }
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        stop_response = MagicMock()
        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=stop_response,
        )
        registry.invoke_callbacks(model_event)

        assert manager.total_input_tokens == 100
        assert manager.total_output_tokens == 50
        assert manager.total_tokens_used == 150

    def test_after_model_call_skipped_without_stop_response(self, manager, mock_agent):
        """Test that tracking is skipped when model call has no stop_response."""
        registry = HookRegistry()
        manager.register_hooks(registry)

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=None,
        )
        registry.invoke_callbacks(model_event)

        assert manager.total_tokens_used == 0

    def test_cumulative_token_tracking(self, manager, mock_agent):
        """Test that tokens accumulate across model calls."""
        registry = HookRegistry()
        manager.register_hooks(registry)

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        for i in range(1, 4):
            mock_cycle = MagicMock()
            mock_cycle.usage = {
                "inputTokens": 100 * i,
                "outputTokens": 50 * i,
                "totalTokens": 150 * i,
            }
            mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

            model_event = AfterModelCallEvent(
                agent=mock_agent,
                invocation_state={"agent": mock_agent},
                stop_response=MagicMock(),
            )
            registry.invoke_callbacks(model_event)

        # Final values (cumulative usage from cycles: 100, 200, 300 -> delta tracking)
        assert manager.total_input_tokens == 300
        assert manager.total_output_tokens == 150


class TestBudgetLimits:
    """Tests for budget limit enforcement."""

    def test_per_invocation_limit_exceeded_raises_error(self):
        """Test that exceeding per-invocation limit raises error."""
        manager = TokenBudgetManager(
            max_tokens_per_invocation=100,
            strict_enforcement=True,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 150, "outputTokens": 50, "totalTokens": 200}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        with pytest.raises(TokenBudgetExceededError) as exc_info:
            registry.invoke_callbacks(model_event)

        assert exc_info.value.limit_type == "per_invocation"
        assert exc_info.value.limit_value == 100
        assert exc_info.value.actual_value == 200

    def test_total_limit_exceeded_raises_error(self):
        """Test that exceeding total limit raises error."""
        manager = TokenBudgetManager(
            max_total_tokens=100,
            strict_enforcement=True,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 80, "outputTokens": 50, "totalTokens": 130}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        with pytest.raises(TokenBudgetExceededError) as exc_info:
            registry.invoke_callbacks(model_event)

        assert exc_info.value.limit_type == "total"
        assert exc_info.value.limit_value == 100

    def test_limit_exceeded_with_non_strict_enforcement_logs_warning(self):
        """Test that non-strict enforcement logs warning instead of raising."""
        manager = TokenBudgetManager(
            max_total_tokens=100,
            strict_enforcement=False,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 80, "outputTokens": 50, "totalTokens": 130}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        # Should not raise
        registry.invoke_callbacks(model_event)
        assert manager.total_tokens_used == 130

    def test_budget_exceeded_callback_can_override_action(self):
        """Test that budget exceeded callback can return CONTINUE action."""
        callback = MagicMock(return_value=BudgetAction.CONTINUE)
        manager = TokenBudgetManager(
            max_total_tokens=100,
            strict_enforcement=True,
            on_budget_exceeded=callback,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 80, "outputTokens": 50, "totalTokens": 130}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        # Should not raise because callback returns CONTINUE
        registry.invoke_callbacks(model_event)
        callback.assert_called_once()

    def test_pre_invocation_check_for_exhausted_budget(self):
        """Test that budget is checked before invocation starts."""
        manager = TokenBudgetManager(max_total_tokens=100, strict_enforcement=True)

        # Manually set usage to exceed limit
        manager._total_input_tokens = 80
        manager._total_output_tokens = 30

        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})

        with pytest.raises(TokenBudgetExceededError):
            registry.invoke_callbacks(before_event)


class TestWarningCallbacks:
    """Tests for warning threshold callbacks."""

    def test_warning_callback_triggered_at_threshold(self):
        """Test that warning callback is triggered at threshold."""
        warning_callback = MagicMock()
        manager = TokenBudgetManager(
            max_total_tokens=100,
            warn_threshold_percent=80.0,
            on_budget_warning=warning_callback,
            strict_enforcement=False,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 50, "outputTokens": 35, "totalTokens": 85}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )
        registry.invoke_callbacks(model_event)

        warning_callback.assert_called_once()
        snapshot = warning_callback.call_args[0][0]
        assert isinstance(snapshot, TokenUsageSnapshot)
        assert snapshot.percent_used >= 80.0

    def test_warning_callback_only_triggered_once(self):
        """Test that warning callback is only triggered once."""
        warning_callback = MagicMock()
        manager = TokenBudgetManager(
            max_total_tokens=100,
            warn_threshold_percent=50.0,
            on_budget_warning=warning_callback,
            strict_enforcement=False,
        )
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()

        for i in range(3):
            mock_cycle = MagicMock()
            mock_cycle.usage = {"inputTokens": 30 + i * 20, "outputTokens": 0, "totalTokens": 30 + i * 20}
            mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

            if i == 0:
                before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
                registry.invoke_callbacks(before_event)

            model_event = AfterModelCallEvent(
                agent=mock_agent,
                invocation_state={"agent": mock_agent},
                stop_response=MagicMock(),
            )
            registry.invoke_callbacks(model_event)

        # Warning should only be called once even though we exceeded threshold multiple times
        assert warning_callback.call_count == 1

    def test_usage_update_callback_called_on_each_model_call(self):
        """Test that usage update callback is called after each model call."""
        update_callback = MagicMock()
        manager = TokenBudgetManager(on_usage_update=update_callback)
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        for _ in range(3):
            model_event = AfterModelCallEvent(
                agent=mock_agent,
                invocation_state={"agent": mock_agent},
                stop_response=MagicMock(),
            )
            registry.invoke_callbacks(model_event)

        assert update_callback.call_count == 3


class TestUsageSnapshot:
    """Tests for TokenUsageSnapshot functionality."""

    def test_snapshot_contains_correct_data(self):
        """Test that usage snapshot contains correct data."""
        manager = TokenBudgetManager(max_total_tokens=1000)
        manager._total_input_tokens = 100
        manager._total_output_tokens = 50
        manager._total_cache_read_tokens = 20
        manager._total_cache_write_tokens = 10
        manager._invocation_count = 3

        snapshot = manager.get_usage_snapshot()

        assert snapshot.input_tokens == 100
        assert snapshot.output_tokens == 50
        assert snapshot.total_tokens == 150
        assert snapshot.cache_read_tokens == 20
        assert snapshot.cache_write_tokens == 10
        assert snapshot.invocation_count == 3
        assert snapshot.percent_used == 15.0
        assert snapshot.budget_limit == 1000

    def test_snapshot_percent_used_capped_at_100(self):
        """Test that percent_used is capped at 100."""
        manager = TokenBudgetManager(max_total_tokens=100)
        manager._total_input_tokens = 150
        manager._total_output_tokens = 100

        snapshot = manager.get_usage_snapshot()

        assert snapshot.percent_used == 100.0

    def test_snapshot_no_budget_limit(self):
        """Test snapshot when no budget limit is set."""
        manager = TokenBudgetManager()
        manager._total_input_tokens = 100

        snapshot = manager.get_usage_snapshot()

        assert snapshot.budget_limit is None
        assert snapshot.percent_used == 0.0


class TestRemainingBudget:
    """Tests for remaining budget calculation."""

    def test_remaining_budget_calculation(self):
        """Test remaining budget calculation."""
        manager = TokenBudgetManager(max_total_tokens=1000)
        manager._total_input_tokens = 300
        manager._total_output_tokens = 200

        remaining = manager.get_remaining_budget()

        assert remaining == 500

    def test_remaining_budget_never_negative(self):
        """Test that remaining budget is never negative."""
        manager = TokenBudgetManager(max_total_tokens=100)
        manager._total_input_tokens = 150
        manager._total_output_tokens = 100

        remaining = manager.get_remaining_budget()

        assert remaining == 0

    def test_remaining_budget_none_when_no_limit(self):
        """Test that remaining budget is None when no limit is set."""
        manager = TokenBudgetManager()

        remaining = manager.get_remaining_budget()

        assert remaining is None


class TestInvocationHistory:
    """Tests for invocation history tracking."""

    def test_invocation_history_recorded(self):
        """Test that invocation history is recorded correctly."""
        manager = TokenBudgetManager()
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )
        registry.invoke_callbacks(model_event)

        after_event = AfterInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(after_event)

        history = manager.get_invocation_history()
        assert len(history) == 1
        assert history[0].input_tokens == 100
        assert history[0].output_tokens == 50
        assert history[0].total_tokens == 150
        assert history[0].end_time is not None
        assert history[0].duration_seconds is not None

    def test_invocation_history_is_copy(self):
        """Test that get_invocation_history returns a copy."""
        manager = TokenBudgetManager()

        # Add some data to internal history
        manager._invocation_history.append(InvocationUsage())

        history1 = manager.get_invocation_history()
        history2 = manager.get_invocation_history()

        assert history1 is not history2
        assert history1 is not manager._invocation_history


class TestReset:
    """Tests for reset functionality."""

    def test_reset_clears_all_usage(self):
        """Test that reset clears all usage statistics."""
        manager = TokenBudgetManager(max_total_tokens=1000)
        manager._total_input_tokens = 500
        manager._total_output_tokens = 300
        manager._invocation_count = 5
        manager._warning_triggered = True
        manager._invocation_history.append(InvocationUsage())

        manager.reset()

        assert manager.total_input_tokens == 0
        assert manager.total_output_tokens == 0
        assert manager.total_tokens_used == 0
        assert manager.invocation_count == 0
        assert manager._warning_triggered is False
        assert len(manager.get_invocation_history()) == 0


class TestStatePersistence:
    """Tests for state persistence."""

    def test_get_state_returns_correct_data(self):
        """Test that get_state returns correct state data."""
        manager = TokenBudgetManager()
        manager._total_input_tokens = 100
        manager._total_output_tokens = 50
        manager._invocation_count = 2
        manager._warning_triggered = True

        state = manager.get_state()

        assert state["__name__"] == "TokenBudgetManager"
        assert state["total_input_tokens"] == 100
        assert state["total_output_tokens"] == 50
        assert state["invocation_count"] == 2
        assert state["warning_triggered"] is True

    def test_restore_from_state(self):
        """Test that state can be restored correctly."""
        original = TokenBudgetManager()
        original._total_input_tokens = 100
        original._total_output_tokens = 50
        original._invocation_count = 2

        state = original.get_state()

        restored = TokenBudgetManager()
        restored.restore_from_state(state)

        assert restored.total_input_tokens == 100
        assert restored.total_output_tokens == 50
        assert restored.invocation_count == 2

    def test_restore_from_invalid_state_raises_error(self):
        """Test that restoring from invalid state raises error."""
        manager = TokenBudgetManager()

        with pytest.raises(ValueError, match="State must be a dictionary"):
            manager.restore_from_state("not a dict")

        with pytest.raises(ValueError, match="Invalid state"):
            manager.restore_from_state({"__name__": "WrongClass"})

    def test_invocation_history_persisted(self):
        """Test that invocation history is persisted in state."""
        manager = TokenBudgetManager()
        manager._invocation_history.append(
            InvocationUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                model_calls=2,
                start_time=1000.0,
                end_time=1010.0,
                duration_seconds=10.0,
            )
        )

        state = manager.get_state()
        assert len(state["invocation_history"]) == 1
        assert state["invocation_history"][0]["input_tokens"] == 100

        restored = TokenBudgetManager()
        restored.restore_from_state(state)

        history = restored.get_invocation_history()
        assert len(history) == 1
        assert history[0].input_tokens == 100
        assert history[0].duration_seconds == 10.0


class TestCostEstimation:
    """Tests for cost estimation functionality."""

    def test_estimate_cost_with_all_prices(self):
        """Test cost estimation with all price types."""
        manager = TokenBudgetManager()
        manager._total_input_tokens = 1000
        manager._total_output_tokens = 500
        manager._total_cache_read_tokens = 200
        manager._total_cache_write_tokens = 100

        cost = manager.estimate_cost(
            input_token_price=0.01,
            output_token_price=0.03,
            cache_read_price=0.005,
            cache_write_price=0.01,
        )

        expected = (1000 / 1000 * 0.01) + (500 / 1000 * 0.03) + (200 / 1000 * 0.005) + (100 / 1000 * 0.01)
        assert cost == pytest.approx(expected)

    def test_estimate_cost_with_zero_usage(self):
        """Test cost estimation with zero usage."""
        manager = TokenBudgetManager()

        cost = manager.estimate_cost(input_token_price=0.01, output_token_price=0.03)

        assert cost == 0.0


class TestThreadSafety:
    """Tests for thread safety."""

    def test_concurrent_usage_tracking(self):
        """Test that concurrent usage tracking is thread-safe."""
        manager = TokenBudgetManager()
        iterations = 100
        threads = []

        def increment_usage():
            for _ in range(iterations):
                with manager._lock:
                    manager._total_input_tokens += 1
                    manager._total_output_tokens += 1

        for _ in range(10):
            t = threading.Thread(target=increment_usage)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert manager.total_input_tokens == 1000
        assert manager.total_output_tokens == 1000

    def test_concurrent_snapshot_reads(self):
        """Test that concurrent snapshot reads are safe."""
        manager = TokenBudgetManager(max_total_tokens=10000)
        manager._total_input_tokens = 500
        manager._total_output_tokens = 300

        snapshots = []

        def read_snapshot():
            for _ in range(100):
                snapshots.append(manager.get_usage_snapshot())

        threads = [threading.Thread(target=read_snapshot) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(snapshots) == 500
        for snapshot in snapshots:
            assert snapshot.total_tokens == 800


class TestRepr:
    """Tests for string representation."""

    def test_repr_with_limits(self):
        """Test __repr__ with limits set."""
        manager = TokenBudgetManager(
            max_total_tokens=1000,
            max_tokens_per_invocation=500,
        )
        manager._total_input_tokens = 200
        manager._total_output_tokens = 100
        manager._invocation_count = 2

        repr_str = repr(manager)

        assert "TokenBudgetManager" in repr_str
        assert "total_used=300" in repr_str
        assert "limit=1000" in repr_str
        assert "remaining=700" in repr_str
        assert "per_invocation_limit=500" in repr_str
        assert "invocations=2" in repr_str

    def test_repr_without_limits(self):
        """Test __repr__ without limits."""
        manager = TokenBudgetManager()
        manager._invocation_count = 1

        repr_str = repr(manager)

        assert "TokenBudgetManager" in repr_str
        assert "total_used=0" in repr_str
        assert "limit=" not in repr_str
        assert "invocations=1" in repr_str


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_callback_exception_does_not_break_tracking(self):
        """Test that callback exceptions don't break tracking."""
        update_callback = MagicMock(side_effect=Exception("Callback error"))
        manager = TokenBudgetManager(on_usage_update=update_callback)
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_cycle = MagicMock()
        mock_cycle.usage = {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150}
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = [mock_cycle]

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        # Should not raise despite callback exception
        registry.invoke_callbacks(model_event)
        assert manager.total_tokens_used == 150

    def test_missing_agent_in_invocation_state(self):
        """Test handling of missing agent in invocation state."""
        manager = TokenBudgetManager()
        registry = HookRegistry()
        manager.register_hooks(registry)

        model_event = AfterModelCallEvent(
            agent=MagicMock(),
            invocation_state={},  # No agent key
            stop_response=MagicMock(),
        )

        # Should not raise
        registry.invoke_callbacks(model_event)
        assert manager.total_tokens_used == 0

    def test_empty_cycles_list(self):
        """Test handling of empty cycles list."""
        manager = TokenBudgetManager()
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation.cycles = []

        before_event = BeforeInvocationEvent(agent=mock_agent, invocation_state={})
        registry.invoke_callbacks(before_event)

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        # Should not raise
        registry.invoke_callbacks(model_event)
        assert manager.total_tokens_used == 0

    def test_no_latest_agent_invocation(self):
        """Test handling when latest_agent_invocation is None."""
        manager = TokenBudgetManager()
        registry = HookRegistry()
        manager.register_hooks(registry)

        mock_agent = MagicMock()
        mock_agent.event_loop_metrics.latest_agent_invocation = None

        model_event = AfterModelCallEvent(
            agent=mock_agent,
            invocation_state={"agent": mock_agent},
            stop_response=MagicMock(),
        )

        # Should not raise
        registry.invoke_callbacks(model_event)
        assert manager.total_tokens_used == 0
