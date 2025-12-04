# silicon.py
import os
import base64
import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SILICON_API_KEY")
if not API_KEY:
    raise RuntimeError("Please set SILICON_API_KEY in your environment")

# Endpoints (adjust if SiliconFlow uses different URLs)
BASE_CHAT = "https://api.siliconflow.com/v1/chat/completions"
BASE_IMAGE = "https://api.siliconflow.com/v1/images/generations"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

async def silicon_chat(model: str, messages: list, stream: bool = False):
    """
    Call SiliconFlow chat endpoint.
    If stream True -> yields text chunks (SSE style).
    If stream False -> returns JSON response.
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    async with httpx.AsyncClient(timeout=None) as client:
        if stream:
            # Stream response as text chunks
            async with client.stream("POST", BASE_CHAT, json=payload, headers=HEADERS) as resp:
                async for chunk in resp.aiter_text():
                    # Forward raw chunks (UI should parse or append)
                    yield chunk
        else:
            resp = await client.post(BASE_CHAT, json=payload, headers=HEADERS)
            resp.raise_for_status()
            return resp.json()

async def silicon_image(prompt: str, style: str = None):
    """
    Simple image generation call. Returns JSON result (likely with image URLs or base64).
    style param is optional and passed in payload if provided.
    """
    payload = {
        "model": "qwen-qwen-image",
        "prompt": prompt,
    }
    if style:
        payload["style"] = style

    async with httpx.AsyncClient() as client:
        resp = await client.post(BASE_IMAGE, json=payload, headers=HEADERS)
        resp.raise_for_status()
        return resp.json()