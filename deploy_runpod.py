"""Create RunPod Serverless Template + Endpoint for ghcr.io/lyonadesad/nedrachili-tts:latest."""
from __future__ import annotations

import json
import pathlib
import urllib.request

KEY_PATH = pathlib.Path(r"c:\vpn\certkey\runpod-api-key.txt")
ENDPOINT_ID_PATH = pathlib.Path(r"c:\vpn\certkey\runpod-endpoint-id.txt")
IMAGE = "ghcr.io/lyonadesad/nedrachili-tts:latest"


def gql(query: str, variables: dict | None = None) -> dict:
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "nedrachili/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"GraphQL error: {data['errors']}")
    return data["data"]


def main():
    # 1. Create Serverless Template
    tpl_mut = """
    mutation saveTpl($input: SaveTemplateInput!) {
      saveTemplate(input: $input) {
        id
        name
        imageName
      }
    }
    """
    tpl = gql(tpl_mut, {
        "input": {
            "name": "nedrachili-f5tts-ru",
            "imageName": IMAGE,
            "isServerless": True,
            "containerDiskInGb": 15,
            "volumeInGb": 0,
            "dockerArgs": "",
            "env": [],
        }
    })["saveTemplate"]
    print("Template:", tpl)

    # 2. Create Serverless Endpoint with Flashboot on 16GB/24GB GPUs
    ep_mut = """
    mutation saveEp($input: EndpointInput!) {
      saveEndpoint(input: $input) {
        id
        name
        gpuIds
        templateId
        workersMin
        workersMax
        idleTimeout
      }
    }
    """
    ep = gql(ep_mut, {
        "input": {
            "name": "nedrachili-f5tts-ru",
            "templateId": tpl["id"],
            "gpuIds": "AMPERE_16,ADA_24,AMPERE_24",
            "workersMin": 0,
            "workersMax": 2,
            "idleTimeout": 10,
            "scalerType": "QUEUE_DELAY",
            "scalerValue": 4,
            "flashBootType": "FLASHBOOT",
        }
    })["saveEndpoint"]
    print("Endpoint:", ep)
    ENDPOINT_ID_PATH.write_text(ep["id"] + "\n", encoding="utf-8")
    print(f"Saved endpoint ID {ep['id']} to {ENDPOINT_ID_PATH}")


if __name__ == "__main__":
    main()
