"""Small Home Assistant REST client: list media players, call services."""

from __future__ import annotations

import logging
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

FEATURE_VOLUME_SET = 4
FEATURE_VOLUME_MUTE = 8


class HomeAssistantError(Exception):
    pass


def normalize_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = "http://" + url
    return url


class HomeAssistant:
    def __init__(self, url: str, token: str, session: aiohttp.ClientSession | None = None) -> None:
        self.url = normalize_url(url)
        self.token = token.strip()
        self._session = session

    @property
    def configured(self) -> bool:
        return bool(self.url and self.token)

    async def _request(self, method: str, path: str, payload: Any = None) -> Any:
        if not self.configured:
            raise HomeAssistantError("Home Assistant is niet ingesteld (HA_URL en HA_TOKEN).")
        session = self._session or aiohttp.ClientSession()
        try:
            async with session.request(
                method, self.url + path, json=payload, timeout=aiohttp.ClientTimeout(total=15),
                headers={"Authorization": f"Bearer {self.token}"},
            ) as resp:
                if resp.status >= 400:
                    text = (await resp.text())[:300]
                    raise HomeAssistantError(f"Home Assistant gaf {resp.status} op {path}: {text}")
                return await resp.json(content_type=None)
        except aiohttp.ClientError as err:
            raise HomeAssistantError(f"Home Assistant niet bereikbaar op {self.url}: {err}") from err
        finally:
            if self._session is None:
                await session.close()

    async def media_players(self) -> list[dict[str, Any]]:
        states = await self._request("GET", "/api/states")
        out = []
        for st in states:
            eid = st.get("entity_id", "")
            if not eid.startswith("media_player."):
                continue
            attrs = st.get("attributes", {})
            out.append({
                "entity_id": eid,
                "name": attrs.get("friendly_name") or eid,
                "state": st.get("state"),
                "music_assistant": "mass_player_type" in attrs or "mass_player_id" in attrs,
                "player_type": attrs.get("mass_player_type"),
                "volume_level": attrs.get("volume_level"),
                "is_volume_muted": attrs.get("is_volume_muted"),
                "supported_features": int(attrs.get("supported_features") or 0),
                "group_members": attrs.get("group_members") or [],
            })
        return sorted(out, key=lambda p: (not p["music_assistant"], p["name"].lower()))

    async def state(self, entity_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/api/states/{entity_id}")

    async def call(self, domain: str, service: str, data: dict[str, Any]) -> Any:
        logger.debug("HA %s.%s %s", domain, service, data)
        return await self._request("POST", f"/api/services/{domain}/{service}", data)
