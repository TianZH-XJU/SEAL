# -*- coding: utf-8 -*-
"""Append CA B1/B2 regression tests: max-positional outlier + decode-step path."""
import io

path = "tests/test_gdn340m_adapter.py"
s = io.open(path, encoding="utf-8").read()
test = '''

def test_max_rel_l2_catches_single_outlier():
    """CA B2 regression: a mean over 512 positions can hide one 2.0 outlier."""
    import torch
    import gdn340m_adapter as g1
    fla = torch.zeros(1, 512, 8)
    fla[..., 0] = 1.0  # ||fla[t]|| = 1
    ours = fla.clone()
    ours[0, 300, :] = -1.0  # one position: rel L2 = 2.0
    mean = g1.mean_positional_rel_l2(ours, fla)
    mx = g1.max_positional_rel_l2(ours, fla)
    assert mean < 0.01, mean
    assert abs(mx - 2.0) < 1e-6, mx


def test_acceptance_decode_step_path_runs_and_fails_on_outlier():
    """CA B1 regression: the decode-step comparison must actually execute and
    propagate a step-logit outlier into criterion (a)."""
    import torch
    import gdn340m_adapter as g1

    seq, vocab, steps = 8, 17, 4
    torch.manual_seed(11)
    base = torch.randn(1, seq, vocab)
    states = [torch.randn(1, 4, 256, 256) for _ in range(2)]
    good = _StubSession(base * 1.0005, list(range(10, 20)),
                        [x.clone() for x in states])
    fla = _StubSession(base, list(range(10, 20)), states)
    payload = g1.acceptance_check(None, seq_len=seq, greedy_tokens=steps,
                                  vocab_size=vocab, ours=good, fla=fla)
    assert payload["criteria"]["a_logits_rel_l2"]["decode_steps_n"] == steps
    assert payload["criteria"]["a_logits_rel_l2"]["verdict"] == "PASS"

    bad = _StubSession(base * 1.0005, list(range(10, 20)),
                       [x.clone() for x in states],
                       step_logits=base[:, -1:, :] * 3.0)  # decode rel L2 = 2.0
    payload2 = g1.acceptance_check(None, seq_len=seq, greedy_tokens=steps,
                                   vocab_size=vocab, ours=bad, fla=fla)
    c = payload2["criteria"]["a_logits_rel_l2"]
    assert c["decode_steps_max"] > 1.9, c
    assert c["verdict"] == "FAIL", c
'''
if "test_max_rel_l2_catches_single_outlier" not in s:
    s = s.rstrip() + test + "\n"
    io.open(path, "w", encoding="utf-8").write(s)
    print("appended CA B1/B2 regression tests")
else:
    print("already present")
