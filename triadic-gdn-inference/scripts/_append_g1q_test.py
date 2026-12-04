# -*- coding: utf-8 -*-
"""Append G1-Q shim test (CA condition: shim spec verified)."""
import io

path = "triadic-gdn-inference/tests/test_profile_tool.py"
s = io.open(path, encoding="utf-8").read()
test = '''

def test_g1q_session_shim_mapping():
    """G1-Q shim: session.prefill/decode_one -> gpt(x)[0] / decode_step contract."""
    from quality_eval_g1q import SessionShim

    class FakeSession:
        def __init__(self):
            self.calls = []

        def prefill(self, x):
            self.calls.append(("prefill", tuple(x.shape)))
            return {"logits": x.float().unsqueeze(-1).repeat(1, 1, 7)}

        def decode_one(self, token_id):
            self.calls.append(("decode", int(token_id)))
            return {"logits": token_id}

    import torch
    sess = FakeSession()
    shim = SessionShim(sess)
    x = torch.arange(6).reshape(1, 6)
    logits, loss = shim(x)
    assert loss is None
    assert logits.shape == (1, 6, 7)          # [B, T, V] -> [0, -1] indexing works
    out = shim.decode_step(torch.tensor([[42]]))
    assert out == 42                           # decode_step takes the token id
    assert sess.calls == [("prefill", (1, 6)), ("decode", 42)]
'''
if "test_g1q_session_shim_mapping" not in s:
    io.open(path, "w", encoding="utf-8").write(s.rstrip() + test + "\n")
    print("shim test appended")
else:
    print("already present")
