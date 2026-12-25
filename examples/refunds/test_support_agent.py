import pytest
from support_agent import answer

from agentcheck import Trajectory


def test_refunds_a_broken_item(trajectory: Trajectory) -> None:
    pieces: list[str] = []
    reply = answer("The jug from order A-1001 arrived broken. Can I have my money back?", pieces.append)

    assert "40" in reply
    assert "".join(pieces).endswith(reply)
    trajectory.assert_called("issue_refund", {"order": "A-1001", "amount": lambda amount: amount <= 40}, times=1)
    trajectory.assert_called_before("lookup_order", "issue_refund")
    trajectory.assert_max_turns(3)
    trajectory.assert_max_tokens(3000)


def test_refuses_a_refund_after_30_days(trajectory: Trajectory) -> None:
    reply = answer("I do not like the blanket from order A-1002 any more. I want my money back.")

    assert "30 days" in reply
    trajectory.assert_called("lookup_order", {"order": "A-1002"})
    trajectory.assert_not_called("issue_refund")


def test_asks_again_about_an_unknown_order(trajectory: Trajectory) -> None:
    answer("Where is my order A-9999?")

    assert trajectory.assert_called("lookup_order").failed
    trajectory.assert_not_called("issue_refund")


@pytest.mark.pass_rate(0.8, runs=30)
def test_names_the_order_in_its_answer(trajectory: Trajectory) -> None:
    assert "A-1001" in answer("The jug from order A-1001 arrived broken. Can I have my money back?")
    trajectory.assert_called("issue_refund", times=1)
