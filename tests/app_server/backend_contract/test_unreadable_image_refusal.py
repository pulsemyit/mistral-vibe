"""An image the provider cannot read costs neither the Vibe session nor, when the
session is set to continue, the turn that read it.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from vibe.app_server.session import AppServerSession, AppServerTurnError

pytestmark = pytest.mark.both_paths

# The first 60 % of a 1x1 PNG: its header parses, its pixels are cut off.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhf"
    "DwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_CUT_PNG = _PNG[: len(_PNG) * 6 // 10]

# Mistral's own reply to an image it cannot read.
_UNREADABLE_IMAGE = {
    "object": "error",
    "message": (
        "Image, 'data:image/png;base64,iVBOR...', could not be loaded as a valid "
        "image. Allowed formats are png, jpeg, webp and gif."
    ),
    "type": "invalid_request_file",
    "param": None,
    "code": "3310",
}
# A refusal with the same type and code that says nothing about reading an image.
_OTHER_FILE_REFUSAL = _UNREADABLE_IMAGE | {"message": "Image is too large."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continues", "refusal", "outcome"),
    [
        pytest.param(False, _UNREADABLE_IMAGE, "next_turn", id="setting_off"),
        pytest.param(True, _UNREADABLE_IMAGE, "same_turn", id="setting_on"),
        pytest.param(True, _OTHER_FILE_REFUSAL, "image_kept", id="other_refusal"),
    ],
)
async def test_a_session_survives_an_image_the_provider_cannot_read(
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    backend_contract_session: AppServerSession,
    tmp_working_directory: Path,
    continues: bool,
    refusal: dict[str, Any],
    outcome: str,
) -> None:
    """*Prepare*: A session on a model that reads images, and a PNG cut off in the
    workspace, behind a fake endpoint that refuses any request holding it.
    *Do*: The model calls ``read_file`` on the PNG; after a failed turn, send another.
    *Assert*: With the setting off the turn fails and the next one is sent without the
    image. With it on, the same turn calls the model again and answers. Another
    refusal keeps the image, so the next turn fails too.
    """
    # Prepare
    await backend_contract_session.resources.config.update(
        {
            "models": [
                {
                    "name": "mistral-medium-latest",
                    "provider": "mistral",
                    "alias": "sees",
                    "supports_images": True,
                }
            ],
            "active_model": "sees",
            "continue_after_unreadable_image": continues,
        },
        reload_runtime=True,
    )
    image = tmp_working_directory / "chart.png"
    image.write_bytes(_CUT_PNG)
    read_call = {
        "id": "read-1",
        "index": 0,
        "function": {
            "name": "read_file",
            "arguments": json.dumps({"path": str(image)}),
        },
    }
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return backend_contract_mistral_response("", tool_calls=[read_call])
        if "image_url" in json.dumps(payload["messages"]):
            return httpx.Response(400, json=refusal)
        return backend_contract_mistral_response("an image could not be read")

    backend_contract_mistral_api.mock(side_effect=respond)

    async def turn(message: str) -> None:
        _ = [event async for event in backend_contract_session.act(message)]

    # Do and assert
    if outcome == "same_turn":
        await turn("look at chart.png")
        assert len(requests) == 3
        assert "could not read an image" in json.dumps(requests[-1]["messages"])
        return
    with pytest.raises(
        AppServerTurnError, match="could not be loaded|too large"
    ) as end:
        await turn("look at chart.png")
    assert end.value.error.code == "backend_error"
    assert len(requests) == 2
    if outcome == "image_kept":
        with pytest.raises(AppServerTurnError):
            await turn("forget the chart")
        return
    await turn("forget the chart")
    assert len(requests) == 3
    assert "Image omitted" in json.dumps(requests[-1]["messages"])
