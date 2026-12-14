from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Check:
    name: str
    status: str
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    case: str
    status: str
    checks: List[Check] = field(default_factory=list)
    environment: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "case": self.case,
            "status": self.status,
            "checks": [
                {"name": c.name, "status": c.status, "message": c.message, "details": c.details}
                for c in self.checks
            ],
            "environment": self.environment,
        }
