"""The turn-level session interface the R1 trainer drives, and the request to stream G (runner/episode.py) for it
(TS13).

Why. GRPO needs the policy's own token ids and their logprobs for every turn, sampled by the trainer's colocated
vLLM engine with the trainer's weights (r1/trl_head.py). So the trainer must own the model call, and the
episode runner must own everything else: the server, the kernel, the cells, the stop rules, submit and the reward
inputs. e7/run_e7.Episode.run (and TS3's fork, r2/drive.py) owns the model call itself (model.generate inside its
loop), so R1 drives the episode one turn at a time through act(raw) instead, and repeats e7's stop rules
(codeact_episode.CodeActEpisode). Two copies of the stop rules can drift; the runner should own them once.

THE REQUEST TO STREAM G (runner/episode.py, BUILD_PLAN 1.7, M4): a step API, so a caller that owns the model call
can run the real episode turn by turn:

    ep = Episode(...)                      # as the runner builds it (world / server, task, caps, budget)
    ep.begin()                             # setup, history, prefix; the wall clock starts here
    while not ep.done:
        req = ep.next_request()            # None when a stop rule fires before the request (turn / wall / token cap)
        raw = <the caller's model>(req)    # the caller samples; the runner never sees ids or logprobs
        ep.act_model(raw)                  # one model turn: parse, run the cells, append the tool results, then the
                                           # runner's own post-turn stops (no tool call, usage cap, submitted)
    rec = ep.finish()                      # the record the runner writes anyway (stop, cells, server calls, ...)

  next_request() returns {'messages': the chat messages (e7 shapes: tool content as text or [text item, image items
    with 'size' and, on the real server, 'path' or bytes]), 'max_tokens', 'stop', 'n_prompt_tokens' (the runner's
    count, images expanded)} and applies e7's pre-request stops (turn cap, wall cap, prompt token cap / image limit /
    max_model_len) itself, setting ep.stop.
  act_model(raw, usage=None) takes the reply text up to <|im_end|> and the engine's usage (prompt + completion
    tokens) for e7's usage token cap; it returns the turn record ({'attempted', 'committed', 'calls', 'cells'}).
  ep.stop / ep.done / ep.submitted / ep.server_calls() (S73) / ep.messages as e7's; images reachable as the bytes
    the model saw (real renders), so Recorder 2 stores exactly those bytes.
  The runner's own loop (its model.generate path, the evaluation) becomes the same three calls, so evaluation and
  RL share one implementation of the stops.

Until that exists, R1 uses the protocol below on TS3's drive (r2_source.py) and on the fake source (fake_source.py);
CodeActEpisode keeps e7's stop order (codeact_episode.py) and test_r2_source.py checks it against the drive's run().
"""
from typing import Any, Dict, List, Protocol, runtime_checkable


@runtime_checkable
class CodeActSession(Protocol):
    """What codeact_episode.CodeActEpisode reads and calls (the e7 Episode API that TS3's fork keeps)."""

    messages: List[Dict[str, Any]]          # [system, user, ...] in e7's shapes; appended by act()

    def act(self, raw: str, role: str = 'assistant') -> Dict[str, Any]:
        """One model turn: parse the markup, run the calls, append the assistant message and one tool message per
        call outcome; returns {'attempted', 'committed', 'calls': [{name, args, result}], 'cells'}."""

    def server_calls(self) -> List[Dict[str, Any]]:
        """S73: the calls the server accepted, {turn, name, args}."""

    def close(self) -> None:
        """Release the server, kernel and session folder."""


def check_session(session):
    """The protocol's names on a session object (srv.closed or submitted for the submit state). Returns the missing
    ones."""
    miss = [n for n in ('messages', 'act', 'server_calls', 'close') if not hasattr(session, n)]
    if not (hasattr(session, 'submitted') or hasattr(getattr(session, 'srv', None), 'closed')):
        miss.append('submitted | srv.closed')
    return miss
