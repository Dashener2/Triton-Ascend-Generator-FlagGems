# atanh migration plan

This example shows the expected trace for a GPU-to-Ascend migration:

1. Preserve the NVIDIA kernel as `source_nvidia.py`.
2. Use PyTorch `torch.atanh` as the semantic oracle.
3. Replace CUDA-only launch metadata and use the target backend's pointwise wrapper.
4. Use `tl_extra_shim.atanh` for backend-supported math accuracy.
5. Verify fp32/fp16/bf16, tail shapes, sentinel behavior, A1 interception, and performance in the selected Ascend environment.

This file is a review trace, not a runtime result.
