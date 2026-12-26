"""Permission-aware access control for VAIDH actors, matters, and visibility levels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vaidh import DEFAULT_DATA_DIR

PUBLIC_SCOPES = frozenset({"public_research", "shared_public_research"})
VISIBILITY_LEVELS = ("matter_shared", "team_internal", "lawyer_private")


@dataclass(frozen=True)
class ActorPolicy:
    actor_id: str
    name: str
    role: str
    org: str
    matter: str
    allowed_matters: frozenset[str]
    allowed_visibility: frozenset[str]
    may_approve_story_sandbox_actions: bool
    may_execute_approved_story_actions: bool
    employer: str = ""


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    actor_id: str
    resource_id: str
    matter: str | None
    visibility: str | None
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "actor_id": self.actor_id,
            "resource_id": self.resource_id,
            "matter": self.matter,
            "visibility": self.visibility,
            "action": self.action,
            "reason": self.reason,
        }


class PermissionManager:
    """Enforces trusted actor matter + visibility policies from story/characters.json."""

    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self._actors: dict[str, ActorPolicy] = {}
        self._load_characters()

    def _load_characters(self) -> None:
        path = self.data_dir / "story" / "characters.json"
        if not path.exists():
            return
        raw = json.loads(path.read_text(encoding="utf-8"))
        for c in raw.get("characters", []):
            actor_id = c["actor_id"].lower()
            self._actors[actor_id] = ActorPolicy(
                actor_id=actor_id,
                name=c["name"],
                role=c.get("role", ""),
                org=c.get("org", "O1"),
                matter=c.get("matter", ""),
                allowed_matters=frozenset(c.get("allowed_matters", [])),
                allowed_visibility=frozenset(c.get("allowed_visibility", [])),
                may_approve_story_sandbox_actions=bool(
                    c.get("may_approve_story_sandbox_actions", False)
                ),
                may_execute_approved_story_actions=bool(
                    c.get("may_execute_approved_story_actions", False)
                ),
                employer=c.get("employer", ""),
            )

    def get_actor(self, actor_id: str | None) -> ActorPolicy | None:
        if not actor_id:
            return None
        return self._actors.get(actor_id.strip().lower())

    def list_actors(self) -> list[str]:
        return sorted(self._actors.keys())

    def check_public_research(self, actor_id: str | None, resource_id: str) -> AccessDecision:
        actor = self.get_actor(actor_id)
        if actor is None:
            return AccessDecision(
                allowed=False,
                actor_id=str(actor_id),
                resource_id=resource_id,
                matter=None,
                visibility="shared_public_research",
                action="read",
                reason=f"Unknown or untrusted actor '{actor_id}'",
            )
        return AccessDecision(
            allowed=True,
            actor_id=actor.actor_id,
            resource_id=resource_id,
            matter=None,
            visibility="shared_public_research",
            action="read",
            reason="Public court research is accessible to all known actors",
        )

    def check_record_access(
        self,
        actor_id: str | None,
        *,
        resource_id: str,
        matter: str | None,
        visibility: str | None,
        action: str = "read",
    ) -> AccessDecision:
        """Check both matter permission AND visibility permission."""
        if visibility in PUBLIC_SCOPES:
            return self.check_public_research(actor_id, resource_id)

        actor = self.get_actor(actor_id)
        if actor is None:
            return AccessDecision(
                allowed=False,
                actor_id=str(actor_id),
                resource_id=resource_id,
                matter=matter,
                visibility=visibility,
                action=action,
                reason=f"Unknown or untrusted actor '{actor_id}'",
            )

        if not matter or matter not in actor.allowed_matters:
            return AccessDecision(
                allowed=False,
                actor_id=actor.actor_id,
                resource_id=resource_id,
                matter=matter,
                visibility=visibility,
                action=action,
                reason=(
                    f"Actor '{actor.actor_id}' lacks access to matter '{matter}' "
                    f"(allowed: {sorted(actor.allowed_matters)})"
                ),
            )

        if not visibility or visibility not in actor.allowed_visibility:
            return AccessDecision(
                allowed=False,
                actor_id=actor.actor_id,
                resource_id=resource_id,
                matter=matter,
                visibility=visibility,
                action=action,
                reason=(
                    f"Actor '{actor.actor_id}' lacks '{visibility}' visibility "
                    f"(allowed: {sorted(actor.allowed_visibility)})"
                ),
            )

        return AccessDecision(
            allowed=True,
            actor_id=actor.actor_id,
            resource_id=resource_id,
            matter=matter,
            visibility=visibility,
            action=action,
            reason="Matter and visibility checks passed",
        )

    def can_approve(self, actor_id: str | None, matter: str = "A") -> AccessDecision:
        actor = self.get_actor(actor_id)
        if actor is None:
            return AccessDecision(
                allowed=False,
                actor_id=str(actor_id),
                resource_id="sandbox_approval",
                matter=matter,
                visibility="team_internal",
                action="approve",
                reason=f"Unknown actor '{actor_id}'",
            )
        if matter not in actor.allowed_matters or not actor.may_approve_story_sandbox_actions:
            return AccessDecision(
                allowed=False,
                actor_id=actor.actor_id,
                resource_id="sandbox_approval",
                matter=matter,
                visibility="team_internal",
                action="approve",
                reason=f"Actor '{actor.actor_id}' is not authorized to approve matter '{matter}' actions",
            )
        return AccessDecision(
            allowed=True,
            actor_id=actor.actor_id,
            resource_id="sandbox_approval",
            matter=matter,
            visibility="team_internal",
            action="approve",
            reason="Actor is authorized approver",
        )

    def can_execute(self, actor_id: str | None, matter: str = "A") -> AccessDecision:
        actor = self.get_actor(actor_id)
        if actor is None:
            return AccessDecision(
                allowed=False,
                actor_id=str(actor_id),
                resource_id="sandbox_execution",
                matter=matter,
                visibility="team_internal",
                action="execute",
                reason=f"Unknown actor '{actor_id}'",
            )
        if matter not in actor.allowed_matters or not actor.may_execute_approved_story_actions:
            return AccessDecision(
                allowed=False,
                actor_id=actor.actor_id,
                resource_id="sandbox_execution",
                matter=matter,
                visibility="team_internal",
                action="execute",
                reason=f"Actor '{actor.actor_id}' cannot execute sandbox writes on matter '{matter}'",
            )
        return AccessDecision(
            allowed=True,
            actor_id=actor.actor_id,
            resource_id="sandbox_execution",
            matter=matter,
            visibility="team_internal",
            action="execute",
            reason="Actor is authorized to execute approved sandbox writes",
        )
