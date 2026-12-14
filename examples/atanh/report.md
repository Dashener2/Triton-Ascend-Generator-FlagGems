# atanh validation report

status: `blocked`

| Check | Status | Message |
|---|---|---|
| manifest.required | pass | required intake fields present |
| manifest.inputs | pass | 3 reproducible inputs |
| manifest.tolerance | pass | tolerance declared |
| kernel.entry | pass | atanh |
| kernel.triton | pass | 1 @triton.jit function(s) |
| flaggems.pointwise_dynamic | pass | pointwise_dynamic present |
| flaggems.unary_autograd | pass | unary_autograd present |
| flaggems.tl_extra_shim | pass | tl_extra_shim present |
| reference.entry | pass | atanh_reference |
| runtime | blocked | torch, torch_npu, and triton are required for runtime validation |
