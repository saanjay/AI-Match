import os
import re
import json
import logging
from typing import Any, Dict, Optional, List


import httpx
from fastapi import FastAPI, Request, Header, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse


# ---------- CONFIG ----------
API_KEY = os.getenv("API_KEY", "supersecret")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
NUM_CTX = int(os.getenv("NUM_CTX", "3000"))
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "phi4-mini:latest")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
HTTPX_TIMEOUT = float(os.getenv("HTTPX_TIMEOUT_SECONDS", "60"))  # network timeout for requests

# Tunnel info (optional metadata)
TUNNEL_DOMAIN = "ai.nxtgeek.com"
TUNNEL_ID = "a802b1f1-feee-4c81-8b98-a30028746871"

# ---------- LOGGING ----------
logging.basicConfig(level=getattr(logging, LOG_LEVEL))
logger = logging.getLogger("fastapi-llm")


# ---------- APP ----------
app = FastAPI(
    title="LLM Proxy", 
    version="1.0",
    description=f"FastAPI LLM Proxy accessible via {TUNNEL_DOMAIN}",
    servers=[
        {"url": f"https://{TUNNEL_DOMAIN}", "description": "Production (via Cloudflare Tunnel)"},
        {"url": "http://localhost:8000", "description": "Local development"}
    ]
)


# ---------- UTILITIES ----------
def messages_to_prompt(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"{role.upper()}: {content}")
    return "\n\n".join(parts)



def strip_triple_fences(text: Optional[str]) -> str:
    if not text:
        return ""
    s = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
    s = re.sub(r"```\s*", "", s)
    return s.strip()



def extract_last_json_block(text: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Attempt robust extraction of the last {...} JSON block in `text`.
    Returns parsed dict or None.
    """
    if not text:
        return None
    s = strip_triple_fences(text)


    # find last balanced { ... } block using greedy approach fallback
    # quick heuristic using regex to find braces blocks
    matches = list(re.finditer(r"\{(?:[^{}]|(?R))*\}", s, re.DOTALL)) if False else list(re.finditer(r"\{.*?\}", s, re.DOTALL))
    if matches:
        last = matches[-1].group()
    else:
        # fallback to full text boundaries
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        last = s[start:end + 1]


    # try as-is
    try:
        parsed = json.loads(last)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass


    # remove trailing commas before } or ]
    cleaned = re.sub(r",\s*([\]\}])", r"\1", last)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass


    # last fallback: try to find the largest {...} by scanning outward
    try:
        # find the first '{' and last '}' in the stripped text
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            cand = s[start:end + 1]
            cand = re.sub(r",\s*([\]\}])", r"\1", cand)
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    except Exception:
        return None


    return None



def coerce_experience_years_from_text(s: Optional[str]) -> Optional[int]:
    """
    Extract an integer or a midpoint from a range like "3-5" from a string.
    """
    if not s:
        return None
    m = re.search(r"(\d+)\s*-\s*(\d+)", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return round((a + b) / 2)
    m2 = re.search(r"\b(\d{1,2})\b", s)
    if m2:
        return int(m2.group(1))
    return None



# compact schema hint (used only for retry prompt)
SCHEMA_HINT = (
    '{ "meta": {"client_name":"","requirement_name":"","candidate_name":"","experience_years":0},'
    '"cessr":{"core_domain_alignment":0,"experience_fit":0,"skills":0,"sub_skills":0,"role_alignment":0},'
    '"overall_fit_pct":0,"fit_band_label":"Not a Fit","skills_match":[],"sub_skills_match":[],"hiring_recommendation":{"summary":"","pros":[],"cons":[]},"footer":"" }'
)



# ---------- STRICT SCHEMA VALIDATOR ----------
def validate_strict_schema(obj: Any) -> None:
    """
    Raise ValueError if obj doesn't strictly match the required ATS schema.
    """
    if not isinstance(obj, dict):
        raise ValueError("response not a JSON object")
    top_keys = {"meta", "cessr", "overall_fit_pct", "fit_band_label", "skills_match", "sub_skills_match", "hiring_recommendation", "footer"}
    missing = top_keys - set(obj.keys())
    if missing:
        raise ValueError(f"missing top-level keys: {missing}")


    meta = obj["meta"]
    if not isinstance(meta, dict):
        raise ValueError("meta must be object")
    if not {"client_name", "requirement_name", "candidate_name", "experience_years"}.issubset(set(meta.keys())):
        raise ValueError("meta missing keys")


    cessr = obj["cessr"]
    if not isinstance(cessr, dict):
        raise ValueError("cessr must be object")
    req_cessr = {"core_domain_alignment", "experience_fit", "skills", "sub_skills", "role_alignment"}
    if not req_cessr.issubset(set(cessr.keys())):
        raise ValueError("cessr missing keys")
    for k in req_cessr:
        if not isinstance(cessr.get(k), int):
            raise ValueError(f"cessr.{k} must be integer")


    if not isinstance(obj["overall_fit_pct"], int):
        raise ValueError("overall_fit_pct must be integer")
    if obj["fit_band_label"] not in {"Strong Fit", "Partial Fit", "Not a Fit"}:
        raise ValueError("invalid fit_band_label")


    for item in obj["skills_match"]:
        if not (isinstance(item, dict) and "skill" in item and "match_percent" in item and isinstance(item["match_percent"], int)):
            raise ValueError("invalid skills_match item")


    for item in obj["sub_skills_match"]:
        if not (isinstance(item, dict) and "sub_skill" in item and "match_percent" in item and isinstance(item["match_percent"], int)):
            raise ValueError("invalid sub_skills_match item")


    hr = obj["hiring_recommendation"]
    if not (isinstance(hr, dict) and isinstance(hr.get("summary", ""), str) and isinstance(hr.get("pros", []), list) and isinstance(hr.get("cons", []), list)):
        raise ValueError("invalid hiring_recommendation")



def build_force_json_reprompt(prev_output: str, schema_hint: str) -> str:
    return (
        "Your previous response was NOT valid. YOU MUST RETURN ONLY the exact JSON (no text, no markdown, no fences). "
        "Here is the schema (return only this JSON object):\n\n"
        f"{schema_hint}\n\n"
        "Here is the output you produced previously (for reference):\n\n"
        f"{prev_output}\n\n"
        "Now return only the JSON that matches the schema above."
    )



# ---------- MIDDLEWARE ----------
@app.middleware("http")
async def check_api_key(request: Request, call_next):
    if request.url.path.startswith("/llm"):
        api_key = request.headers.get("x-api-key")
        if api_key != API_KEY:
            logger.warning("Unauthorized request: missing/invalid x-api-key")
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return await call_next(request)



# ---------- HEALTH ----------
@app.get("/health")
async def health():
    return {
        "status": "ok", 
        "tunnel_domain": TUNNEL_DOMAIN,
        "tunnel_id": TUNNEL_ID,
        "message": f"FastAPI LLM Proxy running via Cloudflare Tunnel"
    }



# ---------- PAYLOAD BUILDER ----------
def build_ollama_payload_from_body(body: Dict[str, Any]) -> Dict[str, Any]:
    prompt = body.get("prompt")
    if not prompt and "messages" in body:
        if isinstance(body["messages"], str):
            prompt = body["messages"]
        else:
            prompt = messages_to_prompt(body["messages"])
    if not prompt or not isinstance(prompt, str):
        raise HTTPException(status_code=400, detail="Missing or invalid 'prompt' (send 'prompt' string or 'messages' array)")


    model = body.get("model", DEFAULT_MODEL)
    stream = bool(body.get("stream", False))
    max_tokens = body.get("max_tokens")


    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {"num_ctx": NUM_CTX},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens


    # copy extra fields (safe pass-through)
    for k, v in body.items():
        if k not in ("prompt", "messages", "model", "stream", "max_tokens"):
            payload[k] = v
    return payload



# ---------- LLM ENDPOINT ----------
@app.post("/llm")
async def llm(request: Request, x_api_key: Optional[str] = Header(None)):
    body = await request.json()
    payload = build_ollama_payload_from_body(body)
    logger.debug("Built payload; model=%s stream=%s", payload.get("model"), payload.get("stream"))


    timeout = httpx.Timeout(HTTPX_TIMEOUT, connect=10.0)


    async with httpx.AsyncClient(timeout=timeout) as client:
        # streaming (pass-through)
        if payload.get("stream"):
            try:
                async with client.stream("POST", OLLAMA_URL, json=payload) as ollama_resp:
                    async def streamer():
                        async for line in ollama_resp.aiter_lines():
                            if not line:
                                continue
                            yield line + "\n"
                    return StreamingResponse(streamer(), media_type="text/event-stream")
            except Exception as e:
                logger.exception("Ollama stream error: %s", e)
                raise HTTPException(status_code=502, detail=f"Ollama stream error: {e}")


        # non-streaming path
        try:
            resp = await client.post(OLLAMA_URL, json=payload)
        except Exception as e:
            logger.exception("Error connecting to Ollama: %s", e)
            raise HTTPException(status_code=502, detail=f"Ollama error: {e}")


        # ensure response successful
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            text_preview = (await resp.aread()).decode(errors="ignore") if resp.content else ""
            logger.error("Ollama returned non-200: %s body=%s", exc, text_preview[:500])
            raise HTTPException(status_code=502, detail=f"Ollama status {resp.status_code}")


        # try parse wrapper JSON from backend (many backends wrap text)
        candidate_text = ""
        try:
            resp_json = resp.json()
            if isinstance(resp_json, dict):
                # if model returned the final object exactly, attempt to validate immediately
                try:
                    validate_strict_schema(resp_json)
                    return JSONResponse(content=resp_json)
                except Exception:
                    # try known text keys
                    if isinstance(resp_json.get("response"), str):
                        candidate_text = resp_json["response"]
                    elif isinstance(resp_json.get("text"), str):
                        candidate_text = resp_json["text"]
                    else:
                        # fallback: stringify wrapper
                        candidate_text = json.dumps(resp_json)
            else:
                candidate_text = json.dumps(resp_json)
        except Exception:
            # fallback: raw text
            try:
                # httpx Response.text is safe to access (content already loaded)
                candidate_text = resp.text
            except Exception:
                candidate_text = ""


        candidate_text = candidate_text or ""
        logger.debug("Raw model output preview: %s", candidate_text[:500])


        # helper to autofill meta fields when model omitted them
        def autofill_meta(parsed_obj: Dict[str, Any]) -> None:
            if not isinstance(parsed_obj, dict):
                return
            parsed_obj.setdefault("meta", {})
            pd = body.get("positionDetails") or {}
            # only set if missing or empty
            if pd.get("client_name") and not parsed_obj["meta"].get("client_name"):
                parsed_obj["meta"]["client_name"] = pd.get("client_name")
            if pd.get("requirement_name") and not parsed_obj["meta"].get("requirement_name"):
                parsed_obj["meta"]["requirement_name"] = pd.get("requirement_name")
            parsed_obj["meta"].setdefault("candidate_name", parsed_obj["meta"].get("candidate_name", ""))
            if not isinstance(parsed_obj["meta"].get("experience_years"), int):
                hint = pd.get("experienceRange") or pd.get("EXPECT_EXPERIENCE_YEARS") or body.get("EXPECT_EXPERIENCE_YEARS")
                if hint:
                    coerced = coerce_experience_years_from_text(str(hint))
                    if coerced is not None:
                        parsed_obj["meta"]["experience_years"] = coerced


        # parse last json block if any
        parsed = extract_last_json_block(candidate_text)


        # VALIDATION + single retry logic
        if isinstance(parsed, dict):
            autofill_meta(parsed)
            try:
                validate_strict_schema(parsed)
                return JSONResponse(content=parsed)
            except Exception as ve:
                logger.warning("Initial validation failed: %s", ve)
                # retry once
                try:
                    reprompt = build_force_json_reprompt(candidate_text[:2000], SCHEMA_HINT)
                    retry_payload = {
                        "model": payload.get("model"),
                        "prompt": reprompt,
                        "stream": False,
                        "options": {"num_ctx": NUM_CTX},
                        "max_tokens": 2000,
                        "temperature": 0,
                        "top_p": 1,
                    }
                    r2 = await client.post(OLLAMA_URL, json=retry_payload)
                    try:
                        r2.raise_for_status()
                    except httpx.HTTPStatusError:
                        body_preview = r2.text[:1000] if r2.text else ""
                        logger.error("Retry returned non-200: %s", body_preview)
                        return JSONResponse(status_code=502, content={"error": "Retry non-200 from model", "raw_preview": body_preview})
                    r2_text = r2.text
                    logger.debug("Retry raw text preview: %s", r2_text[:500])
                    parsed2 = extract_last_json_block(r2_text)
                    if isinstance(parsed2, dict):
                        autofill_meta(parsed2)
                        try:
                            validate_strict_schema(parsed2)
                            return JSONResponse(content=parsed2)
                        except Exception as ve2:
                            logger.warning("Retry validation failed: %s", ve2)
                            return JSONResponse(status_code=502, content={"error": "Model output did not match strict schema after retry", "raw_preview": r2_text[:2000]})
                    else:
                        return JSONResponse(status_code=502, content={"error": "Model retry did not contain parsable JSON", "raw_preview": r2_text[:2000]})
                except Exception as e:
                    logger.exception("Retry attempt failed: %s", e)
                    return JSONResponse(status_code=502, content={"error": "Retry attempt failed", "raw_preview": candidate_text[:2000]})
        else:
            # no JSON block in the first output -> try one deterministic retry
            try:
                reprompt = build_force_json_reprompt(candidate_text[:2000], SCHEMA_HINT)
                retry_payload = {
                    "model": payload.get("model"),
                    "prompt": reprompt,
                    "stream": False,
                    "options": {"num_ctx": NUM_CTX},
                    "max_tokens": 2000,
                    "temperature": 0,
                    "top_p": 1,
                }
                r2 = await client.post(OLLAMA_URL, json=retry_payload)
                try:
                    r2.raise_for_status()
                except httpx.HTTPStatusError:
                    body_preview = r2.text[:1000] if r2.text else ""
                    logger.error("Retry returned non-200: %s", body_preview)
                    return JSONResponse(status_code=502, content={"error": "Retry non-200 from model", "raw_preview": body_preview})
                r2_text = r2.text
                parsed2 = extract_last_json_block(r2_text)
                if isinstance(parsed2, dict):
                    autofill_meta(parsed2)
                    try:
                        validate_strict_schema(parsed2)
                        return JSONResponse(content=parsed2)
                    except Exception as ve2:
                        logger.warning("Retry validation failed: %s", ve2)
                        return JSONResponse(status_code=502, content={"error": "Model output did not match strict schema after retry", "raw_preview": r2_text[:2000]})
                else:
                    return JSONResponse(status_code=502, content={"error": "Model output did not contain parsable JSON", "raw_preview": r2_text[:2000]})
            except Exception as e:
                logger.exception("Retry attempt failed: %s", e)
                return JSONResponse(status_code=502, content={"error": "Retry attempt failed", "raw_preview": candidate_text[:2000]})
