from typing import Any, Dict, Optional

from aiohttp import ClientSession

from .util import json_dumps


class HomeAssistant:
    def __init__(
        self,
        token: str,
        websocket_api_url: str = "ws://homeassistant.local:8123/api/websocket",
    ) -> None:
        self.token = token
        self.websocket_api_url = websocket_api_url

    async def render_template(
        self, template: str, variables: Optional[Dict[str, Any]] = None
    ) -> Any:
        current_id = 0

        def next_id() -> int:
            nonlocal current_id
            current_id += 1
            return current_id

        async with ClientSession() as session:
            async with session.ws_connect(
                self.websocket_api_url, max_msg_size=0
            ) as websocket:
                # Authenticate
                msg = await websocket.receive_json()
                assert msg["type"] == "auth_required", msg

                await websocket.send_json(
                    {
                        "type": "auth",
                        "access_token": self.token,
                    },
                    dumps=json_dumps,
                )

                msg = await websocket.receive_json()
                assert msg["type"] == "auth_ok", msg

                await websocket.send_json(
                    {
                        "id": next_id(),
                        "type": "render_template",
                        "template": template,
                        "variables": variables or {},
                    },
                    dumps=json_dumps,
                )
                msg = await websocket.receive_json()
                assert msg["type"] == "result"
                assert msg["success"], msg

                msg = await websocket.receive_json()
                assert msg["type"] == "event"

                return msg["event"]["result"]

    async def trigger_service(
        self,
        domain: str,
        service: str,
        service_data: Optional[Dict[str, Any]] = None,
        target: Optional[Dict[str, Any]] = None,
    ) -> None:
        current_id = 0

        def next_id() -> int:
            nonlocal current_id
            current_id += 1
            return current_id

        async with ClientSession() as session:
            async with session.ws_connect(
                self.websocket_api_url, max_msg_size=0
            ) as websocket:
                # Authenticate
                msg = await websocket.receive_json()
                assert msg["type"] == "auth_required", msg

                await websocket.send_json(
                    {
                        "type": "auth",
                        "access_token": self.token,
                    },
                    dumps=json_dumps,
                )

                msg = await websocket.receive_json()
                assert msg["type"] == "auth_ok", msg

                await websocket.send_json(
                    {
                        "id": next_id(),
                        "type": "call_service",
                        "domain": domain,
                        "service": service,
                        "service_data": service_data or {},
                        "target": target or {},
                    },
                    dumps=json_dumps,
                )
                msg = await websocket.receive_json()
                assert msg["success"], msg
