import triton
import triton.language as tl

from flag_gems.utils import tl_extra_shim
from flag_gems.utils import pointwise_dynamic


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def atanh_func(x):
    return tl_extra_shim.atanh(x.to(tl.float32))


def atanh(x):
    return atanh_func(x.contiguous())
