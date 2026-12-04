# -*- coding: utf-8 -*-
import io

path = "tests/test_gdn340m_adapter.py"
s = io.open(path, encoding="utf-8").read()
test = '''

def test_official_bundle_session_replay(tmp_path):
    """Plan Auditor G1 fix: npz official bundle replay (no second model in memory)."""
    import numpy as np
    import torch
    import gdn340m_adapter as g1

    vocab, seq, greedy, n_layers = 11, 4, 3, 2
    rng = np.random.default_rng(0)
    payload = {
        "prefill_logits": rng.normal(size=(1, seq, vocab)).astype("float32"),
        "greedy_tokens": np.asarray([5, 6, 7], dtype="int64"),
        "step_logits": rng.normal(size=(greedy, vocab)).astype("float32"),
        "n_layers": np.asarray(n_layers),
    }
    for i in range(n_layers):
        payload[f"state_{i}"] = rng.normal(size=(1, 2, 8, 8)).astype("float32")
    p = tmp_path / "bundle.npz"
    np.savez_compressed(str(p), **payload)

    sess = g1.OfficialBundleSession(p)
    pref = sess.prefill(torch.zeros(1, seq, dtype=torch.long))
    assert pref["logits"].shape == (1, seq, vocab)
    assert len(pref["states"]) == n_layers
    assert sess.greedy(None, 99) == [5, 6, 7]
    for i, tok in enumerate([5, 6, 7]):
        out = sess.decode_one(tok)
        assert out["logits"].shape == (1, 1, vocab)
        assert torch.allclose(out["logits"][0, 0],
                              torch.from_numpy(payload["step_logits"][i]))
    import pytest
    with pytest.raises(RuntimeError):
        sess.decode_one(5)  # exhausted
'''
if "test_official_bundle_session_replay" not in s:
    s = s.rstrip() + test + "\n"
    io.open(path, "w", encoding="utf-8").write(s)
    print("appended bundle test")
else:
    print("already present")
