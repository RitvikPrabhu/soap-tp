"""Public TP-SOAP API and compatibility imports."""
import sys as _sys

from . import distributed, bootstrap
from .soap import DistributedSOAP, soap_step
from .bootstrap import TPBootstrap

# Old names point to the consolidated code, not copies of its state.
ordinary = fp32 = distributed
blocked_qr = bootstrap
for _name, _module in (("ordinary", ordinary), ("fp32", fp32),
                       ("blocked_qr", blocked_qr)):
    _sys.modules[f"{__name__}.{_name}"] = _module

del _sys, _name, _module
__all__ = ["soap_step", "DistributedSOAP", "TPBootstrap"]
