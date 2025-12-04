# main.py
import re
import json
from typing import Optional, List
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

from silicon import silicon_chat, silicon_image

load_dotenv()

app = FastAPI(title="ZenoAI Backend - Smart Router")

# CORS (allow all by default; tighten in production)
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in allowed_origins.split(",")] if allowed_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Intent / Name Handling
# -----------------------

NAME_ALIASES = [
    r"what('?s| is)? your name",
    r"who are you",
    r"what do i call you",
    r"your name\??"
]
NAME_REGEX = re.compile("|".join(NAME_ALIASES), re.IGNORECASE)

IMAGE_GEN_KEYWORDS = [
    "generate", "create image", "draw", "make an image", "imagegen", "make picture", "create picture", "render"
]
VISION_KEYWORDS = [
    "what is in this image", "what is in this photo", "what's in this image", "analyze this image",
    "describe this image", "what do you see", "what's in the photo", "identify", "recognize"
]
DEEP_THOUGHT_KEYWORDS = [
    "explain", "why", "how", "compare", "plan", "strategy", "design", "implement", "prove", "derive"
]

def detect_intent_from_text(text: str) -> str:
    """Return one of: image_gen, vision, deep_reason, text"""
    txt = text.lower()

    # Image generation intent by keywords
    for kw in IMAGE_GEN_KEYWORDS:
        if kw in txt:
            return "image_gen"

    # Vision (asks about an image)
    for kw in VISION_KEYWORDS:
        if kw in txt:
            return "vision"

    # Deep reasoning: heuristics (long question or deep keywords)
    for kw in DEEP_THOUGHT_KEYWORDS:
        if kw in txt:
            return "deep_reason"

    # default text chat
    return "text"

def is_name_question(text: str) -> bool:
    return bool(NAME_REGEX.search(text))

# -----------------------
# Model selection rules
# -----------------------
# qwen3-vl-32b -> vision + heavy reasoning
# qwen2.5-vl-32b -> light/normal chat
# qwen-qwen-image -> image generation

VISION_MODEL = "qwen3-vl-32b"
HEAVY_MODEL = "qwen3-vl-32b"
LIGHT_MODEL = "qwen2.5-vl-32b"
IMAGE_GEN_MODEL = "qwen-qwen-image"  # used inside silicon_image()

BOT_DISPLAY_NAME = "ZenoAI"

# -----------------------
# API Endpoint
# -----------------------

@app.post("/chat")
async def chat_endpoint(
    request: Request,
    image: Optional[UploadFile] = File(default=None)
):
    """
    Unified /chat endpoint.
    Accepts JSON body with fields:
      - message: user's text message (required if no image uploaded)
      - messages: optional chat history (list of {role, content})
      - stream: bool (default False) -> if True, backend will stream model output
      - prompt: alternative field for image generation prompts
      - task: optional override: ("text","vision","image_gen")
    If image is present, vision routing is used automatically.
    """

    # parse body safely (supports multipart/form-data + JSON)
    try:
        body = await request.json()
    except Exception:
        # If request is multipart/form-data (image + fields), FastAPI already parsed form fields; get from query params
        form = await request.form()
        body = dict(form)

    # Normalize keys
    user_message = body.get("message") or ""
    messages = body.get("messages") or []
    stream = bool(body.get("stream", False))
    prompt = body.get("prompt")
    task_override = body.get("task")  # optional: frontend can force task

    # If messages is a JSON string (from form), try to parse
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except Exception:
            # fallback: wrap user_message
            messages = [{"role": "user", "content": user_message}]

    # -----------------------
    # 1) Name handler - short-circuit
    # -----------------------
    # If user asked the assistant's name, respond immediately from backend.
    check_text_for_name = user_message or (messages[-1]["content"] if messages else "")
    if check_text_for_name and is_name_question(check_text_for_name):
        reply = f"I am {BOT_DISPLAY_NAME}, your AI assistant."
        return JSONResponse({"model": "internal", "output": reply})

    # -----------------------
    # 2) Decide task / intent
    # -----------------------
    if task_override:
        task = task_override
    else:
        # If an image file is present, treat as vision by default
        if image:
            task = "vision"
        else:
            # If no explicit user_message, but prompt present => maybe image_gen
            if prompt and isinstance(prompt, str) and len(prompt) > 0:
                # Heuristic: if prompt contains image-gen keywords, treat as image_gen
                if any(k in prompt.lower() for k in IMAGE_GEN_KEYWORDS):
                    task = "image_gen"
                else:
                    # fallback: text chat with prompt
                    task = "text"
            else:
                task = detect_intent_from_text(user_message or "")

    # -----------------------
    # 3) Task handling
    # -----------------------
    # IMAGE GENERATION
    if task == "image_gen":
        # use prompt field or the user message
        img_prompt = prompt or user_message
        if not img_prompt:
            raise HTTPException(status_code=400, detail="No prompt provided for image generation")
        # call silicon image generator
        img_resp = await silicon_image(img_prompt)
        return JSONResponse({"model": IMAGE_GEN_MODEL, "task": "image_gen", "result": img_resp})

    # VISION (image analysis)
    if task == "vision":
        # require image OR an image reference in messages
        if not image:
            # maybe the frontend sent an image URL inside messages — allow that too
            found_image_in_messages = False
            for m in messages:
                if isinstance(m.get("content"), dict) and m["content"].get("type") == "image":
                    found_image_in_messages = True
                    break
            if not found_image_in_messages:
                raise HTTPException(status_code=400, detail="Vision task requires an image upload or image content in messages")

        # Build messages payload expected by SiliconFlow.
        # Here we embed a short textual question and attach the image bytes as base64
        image_b64 = None
        if image:
            img_bytes = await image.read()
            image_b64 = base64.b64encode(img_bytes).decode("utf-8")

        # Compose a single message that contains text + image
        user_question = body.get("question") or user_message or "Please analyze this image."
        composed_content = []
        composed_content.append({"type": "text", "text": user_question})
        if image_b64:
            composed_content.append({"type": "image", "image_base64": image_b64})

        messages_payload = [{"role": "user", "content": composed_content}]
        model = VISION_MODEL

        # streaming or non-streaming
        if stream:
            async def event_stream():
                async for chunk in silicon_chat(model, messages_payload, True):
                    yield chunk
            return StreamingResponse(event_stream(), media_type="text/event-stream")
        else:
            resp = await silicon_chat(model, messages_payload, False)
            return JSONResponse({"model": model, "task": "vision", "result": resp})

    # DEFAULT TEXT CHAT (light or heavy)
    # Choose light vs heavy based on detect_intent_from_text result
    if task == "deep_reason":
        model = HEAVY_MODEL
    else:
        model = LIGHT_MODEL

    # Ensure there is at least a user message in messages
    if not messages:
        messages = [{"role": "user", "content": user_message}]

    # Streaming or non-streaming chat
    if stream:
        async def sse_stream():
            async for chunk in silicon_chat(model, messages, True):
                yield chunk
        return StreamingResponse(sse_stream(), media_type="text/event-stream")
    else:
        resp = await silicon_chat(model, messages, False)
        return JSONResponse({"model": model, "task": "text", "result": resp})