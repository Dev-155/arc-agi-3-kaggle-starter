# AGI_8: exact AGI_1 baseline plus one game-agnostic batch safety guard.
# If a direction leaves the entire visible board unchanged, do not repeat that
# same direction again inside the current batch. Return control for re-observation.
import inference.framework.solver as _agi8_solver

_agi8_original_step_env = _agi8_solver._HarnessGameSession.step_env
_AGI8_DIRECTIONS = frozenset({"UP", "DOWN", "LEFT", "RIGHT"})


def _agi8_step_env(self, arguments):
    requested_actions, error = self._normalize_actions(arguments)
    if error is not None or requested_actions is None:
        return self._error_payload(error or "Could not parse action request.")
    if self.should_stop() or _agi8_solver._is_engine_game_over(self.game):
        return self._terminal_payload(requested_actions)

    executed_payloads = []
    total_reward = 0.0
    stop_reason = None
    stop_detail = None
    batch_size = len(requested_actions)
    requested_displays = [
        _agi8_solver._format_action_display(action.id.name, dict(action.data))
        for action in requested_actions
    ]

    for batch_index, action in enumerate(requested_actions, start=1):
        if self.should_stop():
            stop_reason = "stopped"
            break
        if action.id.value not in self.game.current_state.available_actions:
            message = (
                f"{_agi8_solver._format_action_display(action.id.name, dict(action.data))} "
                "is not valid right now."
            )
            if executed_payloads:
                stop_reason = "invalid_action"
                break
            return self._error_payload(message)

        try:
            payload = self._execute_action(
                action,
                batch_index=batch_index,
                batch_size=batch_size,
                flush_viewer_payload=False,
            )
        except Exception as exc:
            if executed_payloads:
                stop_reason = "action_error"
                break
            return self._error_payload(f"{type(exc).__name__}: {exc}")
        executed_payloads.append(payload)
        total_reward += float(payload.get("reward", 0.0) or 0.0)

        if payload.get("run_complete"):
            stop_reason = "run_complete"
            break
        if payload.get("game_over"):
            stop_reason = "game_over"
            break
        if payload.get("level_completed"):
            stop_reason = "level_completed"
            break

        action_display = requested_displays[batch_index - 1]
        next_display = (
            requested_displays[batch_index] if batch_index < batch_size else None
        )
        if (
            not payload.get("board_changed")
            and action_display in _AGI8_DIRECTIONS
            and next_display == action_display
        ):
            stop_reason = "repeated_no_effect"
            stop_detail = (
                f"Stopped before repeating {action_display}: the previous identical "
                "direction left the visible board unchanged. Re-observe before retrying."
            )
            break

    if not executed_payloads:
        return self._error_payload("No action was executed.")

    final_payload = dict(executed_payloads[-1])
    final_payload["reward"] = total_reward
    final_payload["last_reward"] = executed_payloads[-1].get("reward", 0.0)
    final_payload["batched"] = batch_size > 1
    final_payload["requested_count"] = batch_size
    final_payload["executed_count"] = len(executed_payloads)
    final_payload["requested_actions"] = requested_displays
    final_payload["executed_actions"] = [
        str(item.get("action_display") or item.get("action_name") or "")
        for item in executed_payloads
    ]
    final_payload["board_changed"] = any(
        bool(item.get("board_changed")) for item in executed_payloads
    )
    final_payload["stopped_early"] = len(executed_payloads) < batch_size
    if stop_reason is not None:
        final_payload["stop_reason"] = stop_reason
    if stop_detail is not None:
        final_payload["stop_detail"] = stop_detail
    self.write_viewer_payload()
    return final_payload


_agi8_solver._HarnessGameSession.step_env = _agi8_step_env
assert _agi8_solver._HarnessGameSession.step_env is _agi8_step_env
assert bm.solver.concurrency == 28
assert bm.solver.max_runtime_s_per_game == 7920
print("AGI_8 patch: repeated-no-effect batch guard active on exact AGI_1 runtime")

# AGI_9: give inspection-heavy turns one additional model/tool cycle before
# yielding back to the solver. Analyzer instances are created after this cell.
import inference.agent.tool_agent as _agi9_tool_agent

_agi9_original_yield_seconds = (
    _agi9_tool_agent._LOCAL_ANALYZER_YIELD_SECONDS
)
assert _agi9_original_yield_seconds == 60.0
_agi9_tool_agent._LOCAL_ANALYZER_YIELD_SECONDS = 90.0
assert _agi9_tool_agent._LOCAL_ANALYZER_YIELD_SECONDS == 90.0
print(
    "AGI_9 scheduling: AGI_8 guard + analyzer yield budget 60s -> 90s"
)
