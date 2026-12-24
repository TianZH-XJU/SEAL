"""E33: Weight-tying ablation experiment.

Compares token-level credit detectability between:
- Weight-tied Parcae (single adapter shared across all recurrence steps)
- Weight-unshared Parcae (per-step adapters)

Uses E23a-aligned d_spec measurement.
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, r"D:\ccar-lab\acl_root")
sys.path.insert(0, r"D:\ccar-lab\tests")
sys.path.insert(0, r"D:\ccar-lab\nano-vllm")

from common import build, encode, set_prefill, prelude, init_state, coda_losses, states_no_grad, window
from e33_parcae_unshared import ParcaeForCausalLMUnshared

OUT = r"D:\ccar-lab\results\acl_root"
os.makedirs(OUT, exist_ok=True)

PROMPTS = {
    "p1": "The variable alpha has value 47. The variable beta has value 92. The variable gamma has value 13. The variable delta has value 88. Recall that alpha is 47 and beta is 92. The answer for alpha is",
    "p2": "Alice's phone number is 555-1234. Bob's phone number is 555-5678. Carol's phone number is 555-9012. What is Alice's phone number?",
    "p3": "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is",
    "p4": "In 1969, Neil Armstrong walked on the moon. In 1989, the Berlin Wall fell. In 2001, the World Trade Center was attacked. In 2016,",
}
SEEDS = [0, 1, 2]
R = 8
W = 32


def ranks(v):
    """Rank transform with mid-rank averaging for ties (matches e23_bfreeze.py)."""
    o = sorted(range(len(v)), key=lambda k: v[k])
    r = np.zeros(len(v))
    p = 0
    while p < len(o):
        q = p + 1
        while q < len(o) and v[o[q]] == v[o[p]]:
            q += 1
        r[o[p:q]] = (p + q - 1) / 2.0
        p = q
    return r


def sp(a, b, min_n=16):
    """Spearman correlation (rank correlation), matching e23_bfreeze.py exactly."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < min_n or len(b) < min_n:
        return float("nan")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    ra, rb = ranks(list(a)), ranks(list(b))
    ra -= ra.mean()
    rb -= rb.mean()
    return float(np.dot(ra, rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def run_steps(model, x, e, pos, n, freeze_idx=None):
    """Run n recurrence steps, optionally freezing one token."""
    for _ in range(n):
        y = model.core_block_forward(x, e, pos)
        if freeze_idx is None:
            x = y
        else:
            mask = torch.ones(x.shape[0], dtype=torch.bool)
            mask[freeze_idx] = False
            x = torch.where(mask[:, None], y, x)
    return x


def measure_model(model, model_name, model_dir):
    """Measure d_spec for a model using E23a-aligned method.
    
    Args:
        model: ParcaeForCausalLM or ParcaeForCausalLMUnshared
        model_name: string identifier
        model_dir: model directory path
    
    Returns:
        List of d_spec measurements
    """
    print(f"\n{'='*60}")
    print(f"Measuring: {model_name}")
    print(f"{'='*60}")
    
    os.environ["CCAR_MODEL"] = model_dir
    cfg, _, tok, set_context, reset_context = build(R)
    model.eval()
    
    d_specs = []
    for pid, prompt in PROMPTS.items():
        ids = encode(tok, prompt)
        T = ids.numel()
        pos = torch.arange(T, dtype=torch.long)
        
        for seed in SEEDS:
            try:
                set_prefill(set_context, T)
                model._input_ids = ids
                
                e = prelude(model, cfg, ids, pos)
                x0 = init_state(model, e, seed)
                
                with torch.no_grad():
                    states = states_no_grad(model, x0, e, pos, R)
                    Lf = coda_losses(model, cfg, ids, pos, states[R])
                    
                    # Depth self-check
                    _md = float((run_steps(model, states[0].clone(), e, pos, R, None) - states[R]).abs().max())
                    assert _md < 1e-5, f"continuation depth mismatch {pid} s{seed}: {_md}"
                    
                    # Pick token positions
                    candidates = [i for i in range(T - 1) if i + 1 < Lf.numel()]
                    if len(candidates) < 16:
                        continue
                    
                    picked = sorted(candidates[:16])
                    
                    A, BS, BF, EF, BR, ER = [], [], [], [], [], []
                    for i in picked:
                        w0 = window(coda_losses(model, cfg, ids, pos, states[0]), i, W)
                        wf = window(Lf, i, W)
                        if w0 is None or wf is None:
                            continue
                        
                        # Direct intervention
                        x = states[0].clone()
                        x[i] = states[1][i]
                        la = coda_losses(model, cfg, ids, pos, x)
                        A.append(w0[0] - window(la, i, W)[0])
                        
                        # Splice continuation
                        bs = run_steps(model, x, e, pos, R, None)
                        BS.append(wf[0] - window(coda_losses(model, cfg, ids, pos, bs), i, W)[0])
                        
                        # Freeze continuation
                        bf = run_steps(model, x, e, pos, R, i)
                        BF.append(wf[0] - window(coda_losses(model, cfg, ids, pos, bf), i, W)[0])
                        
                        # No-splice freeze
                        ef = run_steps(model, states[0].clone(), e, pos, R, i)
                        EF.append(wf[0] - window(coda_losses(model, cfg, ids, pos, ef), i, W)[0])
                        
                        # Random-freeze sham (circular shift)
                        jrand = (picked.index(i) + 1) % len(picked)
                        xrs = states[0].clone()
                        xrs[i] = states[1][i]
                        br = run_steps(model, xrs, e, pos, R, picked[jrand])
                        BR.append(wf[0] - window(coda_losses(model, cfg, ids, pos, br), i, W)[0])
                        
                        xre = states[0].clone()
                        er = run_steps(model, xre, e, pos, R, picked[jrand])
                        ER.append(wf[0] - window(coda_losses(model, cfg, ids, pos, er), i, W)[0])
                    
                    if len(A) < 16:
                        continue
                    
                    A = np.array(A)
                    BS = np.array(BS)
                    BF = np.array(BF)
                    EF = np.array(EF)
                    BR = np.array(BR)
                    ER = np.array(ER)
                    
                    D = BF - EF
                    DR = BR - ER
                    
                    if np.median(np.abs(D)) < 1e-3:
                        print(f"E33 {pid} s{seed} DEGENERATE med|D|={np.median(np.abs(D)):.2e}", flush=True)
                        continue
                    
                    d_spec = sp(A, D) - sp(A, DR)
                    
                    d_specs.append({
                        "prompt": pid,
                        "seed": seed,
                        "d_spec": d_spec,
                        "n_tokens": len(A),
                        "sp_A_D": sp(A, D),
                        "sp_A_DR": sp(A, DR),
                    })
                    
                    print(f"E33 {model_name} {pid} s{seed} n={len(A)} "
                          f"rho(A,D)={sp(A, D):+.4f} rho(A,DR)={sp(A, DR):+.4f} "
                          f"d_spec={d_spec:+.4f}", flush=True)
                    
                    reset_context()
                    
            except Exception as e:
                print(f"  ERROR: {pid} seed={seed}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"  Total units: {len(d_specs)}")
    if d_specs:
        valid = [d["d_spec"] for d in d_specs if not np.isnan(d["d_spec"])]
        if valid:
            print(f"  Mean d_spec: {np.mean(valid):.4f}")
            print(f"  Std d_spec: {np.std(valid):.4f}")
    
    return d_specs


def main():
    model_dir = r"D:\models\parcae-140m"
    
    # 1. Load weight-tied baseline
    print("Loading weight-tied baseline...")
    os.environ["CCAR_MODEL"] = model_dir
    cfg, tied_model, tok, set_context, reset_context = build(R)
    tied_model.eval()
    
    # 2. Create weight-unshared version
    print("Creating weight-unshared version...")
    unshared_model = ParcaeForCausalLMUnshared(cfg, recurrence_depth=R)
    unshared_model.eval()
    
    # Verify both models have the same weights initially (except adapters)
    tied_adapter_state = tied_model.transformer.adapter.state_dict()
    unshared_adapter_states = [adapter.state_dict() for adapter in unshared_model.transformer.adapter]
    
    for i, adapter_state in enumerate(unshared_adapter_states):
        for key in tied_adapter_state:
            diff = (tied_adapter_state[key] - adapter_state[key]).abs().max().item()
            if diff > 1e-6:
                print(f"WARNING: Adapter {i} weight mismatch for {key}: {diff}")
    
    # 3. Measure both models
    tied_results = measure_model(tied_model, "weight-tied", model_dir)
    unshared_results = measure_model(unshared_model, "weight-unshared", model_dir)
    
    # 4. Compare
    print("\n" + "="*60)
    print("E33 COMPARISON")
    print("="*60)
    
    tied_valid = [d["d_spec"] for d in tied_results if not np.isnan(d["d_spec"])]
    unshared_valid = [d["d_spec"] for d in unshared_results if not np.isnan(d["d_spec"])]
    
    if tied_valid and unshared_valid:
        from scipy import stats
        
        print(f"\nWeight-tied:    mean={np.mean(tied_valid):.4f} +/- {np.std(tied_valid):.4f} (n={len(tied_valid)})")
        print(f"Weight-unshared: mean={np.mean(unshared_valid):.4f} +/- {np.std(unshared_valid):.4f} (n={len(unshared_valid)})")
        
        # Statistical test
        statistic, pvalue = stats.mannwhitneyu(tied_valid, unshared_valid, alternative='two-sided')
        print(f"\nMann-Whitney U test:")
        print(f"  U={statistic:.1f}, p={pvalue:.4f}")
        
        if pvalue < 0.05:
            print("  SIGNIFICANT difference (p < 0.05)")
        else:
            print("  No significant difference (p >= 0.05)")
    
    # 5. Save results
    out_path = os.path.join(OUT, "e33_weight_tying_ablation_v1.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "weight_tied": tied_results,
            "weight_unshared": unshared_results,
            "meta": {
                "model_dir": model_dir,
                "R": R,
                "W": W,
                "seeds": SEEDS,
                "prompts": list(PROMPTS.keys()),
                "method": "E23a-aligned d_spec = sp(A, D) - sp(A, DR)",
            }
        }, f, indent=2)
    
    print(f"\nSaved to {out_path}")
    print("E33_DONE", flush=True)


if __name__ == "__main__":
    main()
