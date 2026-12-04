# P2 Graph Capture — GitHub Code Review Notes

## Date
2026-12-05

## Objective
Understand CUDA Graph capture constraints from upstream implementations before fixing P2 smoke test.

---

## 1. PyTorch CUDAGraph.cpp
**Source**: `pytorch/pytorch` main branch, `aten/src/ATen/cuda/CUDAGraph.cpp`
**Downloaded**: 2026-12-05

### Key findings
1. **Non-default stream required**: `TORCH_CHECK(stream != at::cuda::getDefaultCUDAStream(), "CUDA graphs must be captured on a non-default stream.")` (line 175)
2. **Stream sync illegal during capture**: `cuStreamSynchronize` returns `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` during capture. Any operation that triggers implicit stream sync (like `.item()` on a CUDA tensor) will invalidate capture.
3. **Memory pool isolation**: PyTorch uses a separate memory pool for graph capture allocations. captured tensors get fixed addresses in this pool.

### Relevance to SEAL
The vendored `TriadicLinearAttention/model.py:246` calls `cu_seqlens[-1].item()` inside `prepare_doc_batch()`. This triggers device-to-host sync, which is illegal during stream capture. This was the **primary blocker** for P2 smoke test.

### Fix implication
Must avoid any device-to-host sync inside the captured region. Pre-compute values outside capture or use capture-safe alternatives.

---

## 2. FlashRT graph_runner.py
**Source**: `flashrt-project/FlashRT` main branch, `flash_rt/models/lingbot/graph_runner.py`
**Downloaded**: 2026-12-05

### Key findings
1. **Separate capture stream**: FlashRT creates `capture_stream = torch.cuda.Stream()`, waits for current stream, then captures on the side stream. After capture, current stream waits for capture stream.
2. **Mempool pinning**: `pool = torch.cuda.graph_pool_handle()` is captured in the closure as `_pin = pool` to keep the mempool alive between replays.
3. **Warm-up pattern**: Warm-up runs populate FP8 weight cache, transpose cache, cuBLAS heuristics, and ViT capture cache before capture.

### Relevance to SEAL
Our P2 smoke test should use a similar capture stream pattern for robustness. The mempool pinning is handled automatically by PyTorch's `CUDAGraph` wrapper.

### Fix implication
Adopted FlashRT's capture stream pattern in diagnostic script. Verified that capture succeeds with proper stream handling.

---

## 3. PyTorch cuda_graph_annotations_tutorial.py
**Source**: `pytorch/tutorials` main branch, `advanced_source/cuda_graph_annotations_tutorial.py`
**Downloaded**: 2026-12-05

### Key findings
1. **`enable_annotations=True`**: Can be passed to `torch.cuda.graph()` for kernel annotation support.
2. **`mark_kernels` context manager**: Labels kernels for profiling within captured graphs.
3. **Warm-up on side stream**: Tutorial warms up on a side stream before capture, ensuring all caching allocator state is stable.

### Relevance to SEAL
Not directly used in P2 smoke, but relevant for P3 profiling. The annotation API will help attribute TPOT to specific kernel stages.

---

## 4. PyTorch CUDAGraph Trees Documentation
**Source**: `pytorch/pytorch` main branch, `docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md`

### Key findings
1. **Memory address stability**: CUDA Graphs fix memory addresses. All tensor addresses must be stable across capture and replay.
2. **Live tensor constraints**: Live tensors from previous invocations can conflict with graph replay memory. CUDA Graph Trees checkpoint the memory pool to handle this.
3. **Allocator pools**: Graph capture uses a separate memory pool from eager allocations. This is why our StaticStateArena (fixed-address buffers) is essential for graph legality.

### Relevance to SEAL
Confirms that P1's StaticStateArena design is correct: fixed-address buffers are a prerequisite for legal CUDA Graph capture. The arena ensures state tensors have stable addresses across replay.

---

## 5. NVIDIA/cudnn-frontend pygraph
**Source**: `NVIDIA/cudnn-frontend` develop branch, `python/pygraph/pygraph.cpp`

### Key findings
1. **Variable pack for graph execution**: cuDNN frontend uses `std::unordered_map<int64_t, void*>` to map tensor UIDs to device pointers at graph execution time.
2. **Graph retention**: `cuda_graph_retention` controls whether execution plans and kernel code references are kept alive after graph destruction.
3. **Update vs populate**: `update_cuda_graph` rebinds variable pack to an existing graph; `populate_cuda_graph` creates a new execution plan.

### Relevance to SEAL
Not directly applicable (we use PyTorch's CUDAGraph, not cuDNN frontend), but confirms the general pattern of pointer rebinding for dynamic parameters.

---

## Summary of fixes informed by GitHub review

| Issue | Root cause | GitHub evidence | Fix |
|-------|-----------|-----------------|-----|
| `cuStreamSynchronize` during capture | `prepare_doc_batch` calls `.item()` | PyTorch CUDAGraph.cpp | Monkey-patch with pre-computed `total_tokens` |
| CPU tensor creation during capture | Advanced indexing `[:, [-1], :]` | PyTorch CUDA Graph docs | Monkey-patch `forward` to use basic slicing `[:, -1:, :]` |
| State misalignment | Warm-up + capture at different states than eager baseline | FlashRT warm-up pattern | Remove warm-up; align eager baseline and capture to same prefill state |
| Stream capture invalidation | Capture on default stream | PyTorch CUDAGraph.cpp | Use `torch.cuda.CUDAGraph()` which auto-manages capture stream |

## Files modified this session
- `triadic-gdn-inference/scripts/p2_graph_smoke.py` — capture-safe monkey-patches, state alignment
- `triadic-gdn-inference/scripts/p2_diagnostic.py` — diagnostic script (new)
- `triadic-gdn-inference/scripts/p2_eager_check.py` — eager baseline verification (new)

## Frozen artifacts
- `triadic-gdn-inference/results/end_to_end/p2_graph_smoke.json` — new artifact, PASS verdict
- `triadic-gdn-inference/results/end_to_end/p2_graph_smoke.log` — new artifact, full run log
