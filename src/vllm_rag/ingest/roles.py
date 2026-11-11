"""Author-role classification.

"Maintainer" = GitHub author_association in the configured set (OWNER/MEMBER/COLLABORATOR
by default) OR a user listed in .github/CODEOWNERS at a pinned tag. CODEOWNERS is pinned
in git, so the maintainer set is reproducible; org membership would drift and can be
private. CONTRIBUTOR only means "has a merged commit" and is kept as its own role.
"""

from __future__ import annotations

import re

from .noise import is_bot

_OWNER = re.compile(r"(?<![\w/])@([A-Za-z0-9][A-Za-z0-9-]*)(?![\w/-])")


def parse_codeowners(text: str | None) -> set[str]:
    """Individual logins from CODEOWNERS (team handles like @org/team are skipped)."""
    logins: set[str] = set()
    for line in (text or "").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for token in line.split()[1:]:
            m = _OWNER.fullmatch(token) or None
            if m and "/" not in token:
                logins.add(m.group(1).lower())
    return logins


class RoleClassifier:
    def __init__(self, maintainer_associations: list[str], codeowners: set[str]) -> None:
        self.assocs = {a.upper() for a in maintainer_associations}
        self.codeowners = {c.lower() for c in codeowners}

    def role(self, author: dict | None, association: str | None) -> str:
        if is_bot(author):
            return "bot"
        login = ((author or {}).get("login") or "").lower()
        if (association or "").upper() in self.assocs or (login and login in self.codeowners):
            return "maintainer"
        if (association or "").upper() == "CONTRIBUTOR":
            return "contributor"
        return "user"
