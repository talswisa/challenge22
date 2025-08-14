
from typing import Dict, Optional, Set
import re
import pandas as pd

GUIDE_HINTS = [
    "מדריכ",  # מדריכה / מדריך
    "guide",
    "אתגר 22",
    "אתגר",
]

def infer_role_from_name(name: str) -> Optional[str]:
    n = (name or "").lower()
    for hint in GUIDE_HINTS:
        if hint.lower() in n:
            return "guide"
    return None

def infer_managers_from_system(df: pd.DataFrame) -> Set[str]:
    mgr_events = {"added","removed","settings","photo","description","admins_only","pinned","group_created","name_changed"}
    candidates = set()
    sys = df[df["msg_type"] == "system"]
    sys = sys[sys["sys_event"].isin(mgr_events)]
    for _, row in sys.iterrows():
        actor = row.get("system_actor")
        if isinstance(actor, str) and actor:
            candidates.add(actor)
    return candidates

def build_roles(df: pd.DataFrame, existing_map: Optional[Dict[str,str]] = None) -> Dict[str,str]:
    roles = dict(existing_map or {})
    for name in sorted(set(df["sender"].dropna().tolist() + df["system_actor"].dropna().tolist())):
        if name in roles:
            continue
        inferred = infer_role_from_name(name)
        if inferred:
            roles[name] = inferred

    managers = infer_managers_from_system(df)
    for m in managers:
        roles.setdefault(m, "manager")

    for name in sorted(set(df["sender"].dropna().tolist() + df["system_actor"].dropna().tolist())):
        roles.setdefault(name, "participant")

    return roles
