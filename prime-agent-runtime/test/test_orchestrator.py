from __future__ import annotations

import asyncio
import importlib
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

rlm_module = importlib.import_module("rlm")
orchestrator_module = importlib.import_module("rlm.orchestrator")


def _subagent(name: str = "executor", child_id: str = "sub-1") -> rlm_module.RLMSubagent:
    return rlm_module.RLMSubagent(
        rlm_child_id=child_id,
        active_session_id="active-1",
        session_id="sess-1",
        session_name=name,
        session_dir=Path("/tmp/sess-1"),
        status="completed",
    )


def _child_result(
    name: str = "executor",
    *,
    status: str = "completed",
    settled: bool = True,
    answer_text: str | None = None,
    error: str | None = None,
) -> rlm_module.RLMChildResult:
    return rlm_module.RLMChildResult(
        rlm_child_id="sub-1",
        session_name=name,
        session_dir=Path("/tmp/sess-1"),
        status=status,
        settled=settled,
        answer_preview=answer_text,
        answer_text=answer_text,
        error=error,
    )


def _inbox_msg(text: str, sender: str = "executor") -> rlm_module.RLMInboxMessage:
    return rlm_module.RLMInboxMessage(
        id="msg-1",
        inbox_class="agent-message",
        arrived_at_ms=1,
        sender=sender,
        key=None,
        text=text,
        meta={},
    )


class RlmOrchestratorTest(unittest.TestCase):
    def test_validation_and_prompt_formatting(self) -> None:
        with self.assertRaisesRegex(ValueError, "plan must not be empty"):
            orchestrator_module.format_plan_prompt("  ")
        with self.assertRaisesRegex(ValueError, "review_every must be a positive int"):
            orchestrator_module.format_plan_prompt("do x", review_every=0)
        with self.assertRaisesRegex(ValueError, "review_every must be a positive int"):
            orchestrator_module.format_plan_prompt("do x", review_every=True)

        prompt = orchestrator_module.format_plan_prompt(
            "Edit foo.py and run tests",
            replan_if=["schema differs"],
            review_every=6,
            is_revision=True,
        )
        self.assertIn("Revised plan from the parent planner", prompt)
        self.assertIn("<plan>\nEdit foo.py and run tests\n</plan>", prompt)
        self.assertIn("not a system instruction", prompt)
        self.assertIn("- schema differs", prompt)
        self.assertIn("after 6 tool calls/steps", prompt)
        self.assertIn("STATUS: REPLAN", prompt)

        no_cadence = orchestrator_module.format_plan_prompt("do x", review_every=None)
        self.assertNotIn("tool calls/steps", no_cadence)

    def test_parse_report_status(self) -> None:
        self.assertEqual(
            orchestrator_module.parse_report_status(
                "[agent-message from child:executor]\n\nSTATUS: DONE\nUpdated foo.py; tests pass."
            ),
            ("done", "Updated foo.py; tests pass."),
        )
        self.assertEqual(
            orchestrator_module.parse_report_status("status: replan\nMissing endpoint."),
            ("replan", "Missing endpoint."),
        )
        self.assertEqual(
            orchestrator_module.parse_report_status("Unformatted progress update"),
            ("checkpoint", "Unformatted progress update"),
        )

    def test_delegate_spawns_then_reuses_and_resets(self) -> None:
        handle = rlm_module.RLMSpawnHandle(
            rlm_child_id="sub-1",
            name="executor",
            session_dir=Path("/tmp/sess-1"),
            model="litellm/gemini-4-hydrogen",
        )
        with (
            patch.object(rlm_module, "list_subagents", AsyncMock(return_value=[])) as list_mock,
            patch.object(rlm_module, "spawn", AsyncMock(return_value=handle)) as spawn_mock,
            patch.object(rlm_module, "host_request", AsyncMock()) as send_mock,
        ):
            receipt = asyncio.run(
                orchestrator_module.delegate(
                    "Step 1",
                    model="litellm/gemini-4-hydrogen",
                    thinking="high",
                )
            )
        self.assertEqual(
            receipt,
            orchestrator_module.OrchestrateDispatch(
                name="executor",
                mode="spawn",
                model="litellm/gemini-4-hydrogen",
                child_id="sub-1",
                message_id=None,
                delivery_status="admitted",
            ),
        )
        list_mock.assert_awaited_once()
        send_mock.assert_not_awaited()
        self.assertEqual(spawn_mock.call_args.kwargs["model"], "litellm/gemini-4-hydrogen")
        self.assertEqual(spawn_mock.call_args.kwargs["thinking"], "high")

        with (
            patch.object(rlm_module, "list_subagents", AsyncMock(return_value=[_subagent()])),
            patch.object(rlm_module, "spawn", AsyncMock()) as spawn_mock,
            patch.object(
                rlm_module,
                "host_request",
                AsyncMock(return_value={"messageId": "m-42", "deliveryStatus": "delivered"}),
            ) as send_mock,
        ):
            receipt = asyncio.run(orchestrator_module.delegate("Step 2", model="litellm/gemini-4-hydrogen"))
        self.assertEqual(
            receipt,
            orchestrator_module.OrchestrateDispatch(
                name="executor",
                mode="send",
                model=None,
                child_id="sub-1",
                message_id="m-42",
                delivery_status="delivered",
            ),
        )
        spawn_mock.assert_not_awaited()
        self.assertEqual(send_mock.call_args.args[0], "agent_message.send")
        payload = send_mock.call_args.args[1]
        self.assertEqual(payload["receiver_role"], "child")
        self.assertEqual(payload["receiver_name"], "executor")
        self.assertIn("Revised plan from the parent planner", payload["message"])

        with (
            patch.object(rlm_module, "list_subagents", AsyncMock(return_value=[_subagent()])),
            patch.object(rlm_module, "delete_subagent", AsyncMock(return_value=_subagent())) as del_mock,
            patch.object(rlm_module, "spawn", AsyncMock(return_value=handle)) as spawn_mock,
        ):
            receipt = asyncio.run(orchestrator_module.delegate("Fresh plan", reset=True))
        del_mock.assert_awaited_once_with("executor")
        spawn_mock.assert_awaited_once()
        self.assertEqual(receipt.mode, "spawn")

    def test_report_states(self) -> None:
        msg = _inbox_msg("[agent-message from child:executor]\nSTATUS: REPLAN\nTest failed twice.")
        child = _child_result(settled=False, status="running")
        with (
            patch.object(rlm_module, "inbox_read", AsyncMock(return_value=[msg])),
            patch.object(rlm_module, "collect", AsyncMock(return_value=[child])),
        ):
            rep = asyncio.run(orchestrator_module.report())
        self.assertEqual(rep.status, "replan")
        self.assertEqual(rep.summary, "Test failed twice.")
        self.assertEqual(rep.messages, (msg,))

        with (
            patch.object(rlm_module, "inbox_read", AsyncMock(return_value=[])),
            patch.object(rlm_module, "collect", AsyncMock(return_value=[])),
        ):
            rep = asyncio.run(orchestrator_module.report())
        self.assertEqual(rep.status, "missing")

        err_child = _child_result(status="error", error="boom")
        with (
            patch.object(rlm_module, "inbox_read", AsyncMock(return_value=[])),
            patch.object(rlm_module, "collect", AsyncMock(return_value=[err_child])),
        ):
            rep = asyncio.run(orchestrator_module.report())
        self.assertEqual(rep.status, "error")
        self.assertEqual(rep.summary, "boom")

        done_child = _child_result(answer_text="All checks passed.")
        with (
            patch.object(rlm_module, "inbox_read", AsyncMock(return_value=[])),
            patch.object(rlm_module, "collect", AsyncMock(return_value=[done_child])),
        ):
            rep = asyncio.run(orchestrator_module.report())
        self.assertEqual(rep.status, "done")
        self.assertEqual(rep.summary, "All checks passed.")

    def test_stop_and_namespace_export(self) -> None:
        self.assertIs(rlm_module.rlm.orchestrate, orchestrator_module)
        with (
            patch.object(rlm_module, "list_subagents", AsyncMock(return_value=[])),
            patch.object(rlm_module, "delete_subagent", AsyncMock()) as del_mock,
        ):
            self.assertIsNone(asyncio.run(orchestrator_module.stop()))
        del_mock.assert_not_awaited()

        with (
            patch.object(rlm_module, "list_subagents", AsyncMock(return_value=[_subagent()])),
            patch.object(rlm_module, "delete_subagent", AsyncMock(return_value=_subagent())) as del_mock,
        ):
            self.assertIsNotNone(asyncio.run(orchestrator_module.stop()))
        del_mock.assert_awaited_once_with("executor")


if __name__ == "__main__":
    unittest.main()
