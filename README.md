# Agentcheck

A pytest plugin for testing AI agents that call tools. It records the requests an agent makes to its model once, and replays them from then on.

Tests that ask a real model are slow, cost money and change from run to run, so people skip them. With a recording, the same test runs offline, for free and with the same result every time. When you change a prompt, the test fails and shows what changed.

```python
from support_agent import answer


def test_refunds_a_broken_item(trajectory):
    reply = answer("The jug from order A-1001 arrived broken. Can I have my money back?")

    assert "40" in reply
    trajectory.assert_called("issue_refund", {"order": "A-1001", "amount": lambda amount: amount <= 40}, times=1)
    trajectory.assert_called_before("lookup_order", "issue_refund")
    trajectory.assert_max_turns(3)
```

The agent needs no changes. This works with the official Anthropic SDK for Python, sync and async, with and without streaming.

## Try it

You need [uv](https://docs.astral.sh/uv/). No API key is needed:

```sh
git clone https://github.com/MohamedElGourany/agentcheck
cd agentcheck
uv run pytest examples
uv run agentcheck show examples/refunds/cassettes/test_support_agent/test_refunds_a_broken_item.yaml
```

The last command prints a recording as a conversation:

```
     user    The jug from order A-1001 arrived broken. Can I have my money back?
   1 agent   Let me look that up.
     call    lookup_order(order="A-1001")
     result  {"item": "stoneware jug", "price": 40, "delivered": "2 days ago"}
   2 call    issue_refund(order="A-1001", amount=40)
     result  Paid back 40 for A-1001.
   3 agent   I am sorry about the stoneware jug. You get 40 back for A-1001.
     total   3 turns, 887 tokens in, 88 out
```

Now change a word of the system prompt in [`support_agent.py`](examples/refunds/support_agent.py) and run the tests again:

```
Compared with request 1 of 3 (- recorded, + sent):

  system
    - Refund at most the price of the order, and only within 30 days of delivery.
    + Refund no more than the price of the order, and only within 30 days of delivery.

If this change is intended, record again, which sends real requests:
  pytest 'examples/refunds/test_support_agent.py::test_refunds_a_broken_item' --agentcheck=rewrite
```

**No language model wrote these answers.** I built this without an API key, so the example is recorded against [a small server](examples/refunds/stub_server.py) that imitates the API with fixed rules. Each recording says so at the top. The SDK, the HTTP requests and the streams are real, but Agentcheck has not been used with the real API yet.

## Use it

Agentcheck is not on PyPI, where another project has that name. Install it from GitHub:

```sh
pip install git+https://github.com/MohamedElGourany/agentcheck
```

Add `trajectory` or `cassette` to the arguments of a test, or mark it with `@pytest.mark.cassette`. Then record it, read the recording and commit it:

| | |
| --- | --- |
| `pytest` | replays, and sends nothing for these tests |
| `pytest --agentcheck=record-new` | records tests that have no recording yet, and replays the others |
| `pytest --agentcheck=rewrite` | records all selected tests again |
| `agentcheck list` | lists recordings with their date, turns and tokens |
| `agentcheck show <file>` | prints one as a conversation |
| `agentcheck unused` | finds recordings that belong to no test |

When the `CI` variable is set, only replay is allowed.

### Check what the agent did

| Check | Fails if |
| --- | --- |
| `assert_called(tool, arguments, times=n)` | the tool was not called like that, or not `n` times |
| `assert_not_called(tool, arguments)` | it was |
| `assert_called_before(first, then)` | `then` was called before the result of `first` was known |
| `assert_max_turns(n)` | the model was asked more often |
| `assert_max_tokens(n)` | input and output together used more |

`arguments` lists only what matters. A value can also be a regular expression or a function. A failure shows the whole run and marks the step. This test expected an amount of 25:

```
AssertionError: issue_refund was called, but not with the expected arguments.

     user    The jug from order A-1001 arrived broken. Can I have my money back?
   1 agent   Let me look that up.
     call    lookup_order(order="A-1001")
     result  {"item": "stoneware jug", "price": 40, "delivered": "2 days ago"}
>  2 call    issue_refund(order="A-1001", amount=40)   <-- amount is 40, expected 25
     result  Paid back 40 for A-1001.
   3 agent   I am sorry about the stoneware jug. You get 40 back for A-1001.
     total   3 turns, 887 tokens in, 88 out
```

For anything else, use `trajectory.turns` and `trajectory.tool_calls`.

### Test the model, not only the code

A recording shows that your code still works with one answer. It does not show how often the model gives a good one. For that, run a test many times against the real model:

```python
@pytest.mark.pass_rate(0.8, runs=30)
def test_names_the_order_in_its_answer(trajectory):
    assert "A-1001" in answer("The jug from order A-1001 arrived broken. Can I have my money back?")
```

```
28 of 30 runs passed, which shows a pass rate of at least 80% with 95% confidence.
```

An agent that is really below 80% passes this test in at most 5% of attempts. That takes more passes than most people expect: 14 of 14, 28 of 30 or 45 of 50. A goal that the number of runs cannot show is refused before anything is sent. Runs stop as soon as the result is certain, and an outage of the API ends the test without a verdict.

These tests are skipped in replay mode, and run in both other modes. Leave them out with `-m "not pass_rate"`.

### Settings

Put an `agentcheck_options` fixture in `conftest.py`:

```python
@pytest.fixture(scope="session")
def agentcheck_options():
    return agentcheck.Options(
        secrets=[r"customer-\d+"],  # never written to a recording
        replace={r"Today is \d{4}-\d\d-\d\d": "Today is DATE"},  # request text that changes every day
        ignore=["metadata.user_id"],  # parts of the request to leave out
        passthrough=["localhost"],  # hosts to leave alone
    )
```

[`options.py`](src/agentcheck/options.py) describes them all.

## How it works

```mermaid
flowchart LR
  A[Your agent] --> S[Anthropic SDK]
  S --> T{Agentcheck,<br>in place of the<br>HTTPX2 transport}
  T -->|replay| C[(Recording)]
  T -->|record| M[Model API]
  M -->|secrets masked| C
  C --> R[Trajectory checks]
```

**Requests are compared by meaning.** Method, URL, body and the two `anthropic-` headers count. Key order, header order, compression and the SDK version do not. The example was recorded with SDK 2.25.0, and CI also replays it with 2.0.0.

**A failure cannot get lost.** API clients catch every `Exception`, try again and report a connection error, and many agents catch that one. A request without a recording raises something that is not an `Exception`, like pytest's own failures. If the agent swallows even that, the test still fails at the end. It also fails if the agent makes fewer requests than recorded.

**Recordings are made to be read in a diff.** An agent sends the whole conversation again on every turn. A recording stores each message once, and says which request the next one continues. Changing one line of a prompt [changes one line](tests/test_cassette.py), not one per turn.

**Secrets are masked before anything is written.** Request headers are left out, apart from the two that count. The key in use is masked wherever it appears, as are common token formats, values with names like `password`, and your own patterns, even if a stream splits them over several events.

**A failed test does not replace a good recording.** It may leave a first one behind, so you can work on the test without paying again.

**The pass rate uses the exact binomial test**, not the better-known Wilson interval. Wilson accepts 11 of 11 as proof of 80%, but an agent at exactly 80% gets there in 8.6% of attempts. [`stats.py`](src/agentcheck/stats.py) has the details.

| Where | What |
| --- | --- |
| [`transport.py`](src/agentcheck/transport.py), [`recorder.py`](src/agentcheck/recorder.py) | intercepting, recording and replaying |
| [`request.py`](src/agentcheck/request.py), [`diff.py`](src/agentcheck/diff.py) | comparing requests |
| [`cassette.py`](src/agentcheck/cassette.py), [`body.py`](src/agentcheck/body.py), [`redact.py`](src/agentcheck/redact.py) | the file format and masking |
| [`run.py`](src/agentcheck/run.py), [`trajectory.py`](src/agentcheck/trajectory.py) | reading a run and checking it |
| [`repeat.py`](src/agentcheck/repeat.py), [`stats.py`](src/agentcheck/stats.py) | repeated runs |

## Limits

- It sees only requests made with HTTPX2. The SDK's optional aiohttp client, and tools that use another HTTP library, go to the network as usual.
- The checks understand the Anthropic Messages API. Other JSON APIs are recorded and replayed, but have no trajectory.
- A recording is one answer from one day. Record again from time to time, and use `pass_rate` for what matters.
- Masking finds the key in use, known formats and your patterns. It cannot recognise any secret, so read a recording before you commit it.
- The base URL counts. If you record through a gateway, set the same `ANTHROPIC_BASE_URL` for the tests in CI.
- Recordings keep no timing. Streams are read to the end before the agent sees them, and dropped connections are not recorded.
- One process uses one recording at a time. Run tests in parallel with pytest-xdist, not in threads.
- `pass_rate` relies on parts of pytest that are not public. It is tested with pytest 8.4 and 9.2.

## Development

```sh
uv run pytest
uv run ruff check . && uv run mypy
uv run pytest examples --agentcheck=rewrite    # records the example again, with its own server
```

The tests use the real SDK against a local server, and run whole pytest sessions.

MIT licensed.
