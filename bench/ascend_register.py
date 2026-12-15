import torch
import torch_npu
import kernelgenbench
from sandbox.register import Register


class AscendRegister(Register):
    def for_each(self, last=False):
        self.reg_key = 'PrivateUse1'
        self.reg_bac_key = 'AutogradPrivateUse1'
        self.hits = {}
        super().for_each(last=last)

    def register_impl(self, api, key, fn, has_backward):
        hits = self.hits
        def counted(*args, **kwargs):
            hits[key] = hits.get(key, 0) + 1
            return fn(*args, **kwargs)

        super().register_impl(api, key, counted, has_backward)


class CheckedOps(kernelgenbench.use_ops):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.registrar = AscendRegister

    def __enter__(self):
        try:
            super().__enter__()
        except BaseException:
            self.lib._destroy()
            raise
        self.active = kernelgenbench.current_work_registrar
        return self.active

    def __exit__(self, exc_type, exc, tb):
        hits = self.active and self.active.hits
        self.active = None
        self.lib._destroy()
        super().__exit__(exc_type, exc, tb)
        if exc_type is None and not hits:
            raise RuntimeError('No Ascend candidate dispatch')


def install_ascend_register():
    kernelgenbench.Register = AscendRegister
    kernelgenbench.use_ops = CheckedOps
