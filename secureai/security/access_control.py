"""Module 4: Access control. Role + clearance + department policy, enforced twice:
(1) pushed into the Qdrant query as a payload filter, (2) re-checked on every returned chunk."""
from dataclasses import dataclass

LEVELS = {0: "public", 1: "internal", 2: "confidential", 3: "restricted"}
UPLOAD_ROLES = {"admin", "hr_manager", "engineer", "finance"}
ROLES = {"admin", "hr_manager", "engineer", "finance", "guest"}
DEPARTMENTS = {"IT", "HR", "Engineering", "Finance"}


@dataclass
class UserCtx:
    username: str
    role: str
    clearance: int
    department: str

    def to_dict(self):
        return {"username": self.username, "role": self.role, "clearance": self.clearance,
                "clearance_label": LEVELS[self.clearance], "department": self.department}


def access_spec(user: UserCtx):
    """Filter spec for the vector store. Admins are unrestricted."""
    if user.role == "admin":
        return None
    return {"max_level": user.clearance, "roles": [user.role, "*"], "departments": [user.department, "*"]}


def policy_allows(user: UserCtx, meta: dict) -> bool:
    if user.role == "admin":
        return True
    return (meta["classification_level"] <= user.clearance
            and ("*" in meta["allowed_roles"] or user.role in meta["allowed_roles"])
            and (meta["department"] in ("*", user.department)))


def upload_error(user: UserCtx, level, roles, dept):
    """Validate who may upload and what metadata they may set. Returns (http_status, reason) or None."""
    if user.role not in UPLOAD_ROLES:
        return 403, "your role cannot upload documents"
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 3:
        return 422, "classification level must be an integer from 0 to 3"
    roles = roles or ["*"]
    if len(roles) > 8 or len(set(roles)) != len(roles):
        return 422, "allowed_roles has too many or duplicate entries"
    if "*" in roles and len(roles) > 1:
        return 422, "'*' cannot be combined with specific roles"
    bad = sorted(r for r in roles if r != "*" and r not in ROLES)
    if bad:
        return 422, f"unknown role(s): {', '.join(bad)[:80]}"
    if dept != "*" and dept not in DEPARTMENTS:
        return 422, "unknown department"
    if level > user.clearance:
        return 403, "cannot classify a document above your own clearance"
    if level >= 2 and ("*" in roles or dept == "*"):
        return 422, "confidential and restricted documents need explicit roles and a department"
    if user.role != "admin" and dept not in ("*", user.department):
        return 403, "you can only upload to your own department"
    return None


def can_upload(user: UserCtx, level, roles=None, dept=None) -> tuple:
    e = upload_error(user, level, roles or ["*"], user.department if dept is None else dept)
    return (e is None, e[1] if e else "")


def is_admin(user: UserCtx) -> bool:
    return user.role == "admin"
