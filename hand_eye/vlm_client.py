"""Fast multimodal VLM API client for SO-101 Geometric-Agentic evaluation.

Supports any OpenAI-compatible relay/provider via `requests` (zero extra deps),
handling BOTH `/v1/chat/completions` and `/v1/responses` wire formats automatically.

Usage (quick connectivity & latency test):
  python vlm_client.py --api-base https://.../v1 --api-key sk-... --api-model gpt-6.3-astra
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import time
import cv2
import numpy as np
import requests


SYSTEM_PROMPT = """You are the embodied VLM supervisor for a 5-DoF tabletop robot arm (SO-101) performing:
"Pick up the yellow sponge and place it into the orange pen holder."

You are given:
1. A TOP-down camera image overlaid with a 50 px coordinate grid, a blue circle marking the expected pen holder mouth (HOLDER), and optionally a yellow box + red cross marking a calibrated bright-top-face sponge candidate (CAND) with its 3D base coordinates in mm.
2. A WRIST camera image for secondary confirmation.
3. Structured JSON state including remaining recovery budget.

Decide which ONE tool to call and return STRICT JSON ONLY (no markdown fences, no extra text):
- {"tool": "finish", "reason": "<concise English reason>"}
  Use this when:
  (a) the yellow sponge is already inside the pen holder, OR
  (b) the pen holder was knocked over / rolled out of the blue circle (unsafe to drop), OR
  (c) the sponge was pushed into an unreachable dead-zone right against the robot base/cables, OR
  (d) recovery budget is exhausted (attempt >= max_recoveries).
- {"tool": "geometric_pick_and_place", "u": <float>, "v": <float>, "grasp_h_mm": <float, default 14>, "reason": "<concise English reason>"}
  Use this when the pen holder is upright inside the blue circle, empty, AND the yellow sponge is visibly resting in the reachable tabletop workspace.
  Set (u, v) to the visual center of the yellow sponge (you may use the CAND coordinates directly when the red cross sits cleanly on the sponge, or override using the 50 px grid if CAND is slightly off or missing).
  If a previous recovery nudged the sponge, shift slightly toward the visible sponge center and consider grasp_h_mm=12.
- {"tool": "retry_vla", "reason": "<concise English reason>"}
  Rarely needed; prefer geometric_pick_and_place when the sponge is clearly visible on the table.
"""


def encode_bgr_jpeg_b64(bgr_img: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image for VLM API.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_json_object(text: str) -> dict:
    text = text.strip()
    # Strip markdown code fences if model ignored instruction
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Could not parse JSON from VLM output: {text[:300]}")


class FastVLMClient:
    """Stateless single-turn multimodal VLM supervisor (2-5s latency)."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        wire: str = "auto",
        timeout_s: float = 120.0,
        reasoning_effort: str | None = "low",
    ):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.wire = wire  # "auto", "chat", "responses"
        self.timeout_s = float(timeout_s)
        self.reasoning_effort = reasoning_effort
        self._resolved_wire: str | None = None if wire == "auto" else wire
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    def _call_chat(self, user_text: str, b64_top: str, b64_wrist: str) -> str:
        url = f"{self.api_base}/chat/completions"
        body = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 260,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_top}", "detail": "high"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_wrist}", "detail": "low"}},
                    ],
                },
            ],
        }
        if self.reasoning_effort and ("gpt-5" in self.model or "gpt-6" in self.model or "astra" in self.model or "o3" in self.model or "o4" in self.model):
            body["reasoning_effort"] = self.reasoning_effort
        r = self.session.post(url, json=body, timeout=self.timeout_s)
        if r.status_code >= 400:
            raise RuntimeError(f"chat/completions HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        return str(data["choices"][0]["message"]["content"])

    def _call_responses(self, user_text: str, b64_top: str, b64_wrist: str) -> str:
        url = f"{self.api_base}/responses"
        body: dict = {
            "model": self.model,
            "instructions": SYSTEM_PROMPT,
            "max_output_tokens": 300,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_text},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64_top}", "detail": "high"},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64_wrist}", "detail": "low"},
                    ],
                }
            ],
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        r = self.session.post(url, json=body, timeout=self.timeout_s)
        if r.status_code >= 400:
            raise RuntimeError(f"responses HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        if "output_text" in data and data["output_text"]:
            return str(data["output_text"])
        texts = []
        for item in data.get("output", []):
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    texts.append(str(c["text"]))
        if not texts:
            raise RuntimeError(f"Empty responses output: {str(data)[:300]}")
        return "\n".join(texts)

    def decide(self, request_meta: dict, top_grid_bgr: np.ndarray, wrist_bgr: np.ndarray) -> tuple[dict, float]:
        b64_top = encode_bgr_jpeg_b64(top_grid_bgr, quality=85)
        b64_wrist = encode_bgr_jpeg_b64(wrist_bgr, quality=72)
        summary = {
            "trial": request_meta.get("trial"),
            "attempt": request_meta.get("attempt"),
            "max_recoveries": request_meta.get("max_recoveries"),
            "holder_pixel": request_meta.get("holder_pixel"),
            "bg_diff_candidate": request_meta.get("bg_diff_candidate"),
        }
        user_text = (
            "Inspect Image 1 (TOP with 50px grid, blue HOLDER circle, yellow CAND box) and Image 2 (WRIST).\n"
            f"State JSON:\n{json.dumps(summary, ensure_ascii=False)}\n"
            "Return ONLY one valid JSON tool call."
        )
        t0 = time.perf_counter()
        order = [self._resolved_wire] if self._resolved_wire else ["chat", "responses"]
        last_err = None
        raw_text = None
        for wire in order:
            try:
                raw_text = (
                    self._call_chat(user_text, b64_top, b64_wrist)
                    if wire == "chat"
                    else self._call_responses(user_text, b64_top, b64_wrist)
                )
                self._resolved_wire = wire
                break
            except Exception as exc:
                last_err = exc
                print(f"[VLMClient] wire={wire} failed ({exc}), trying fallback...", flush=True)
        if raw_text is None:
            raise RuntimeError(f"All VLM API wire formats failed. Last error: {last_err}")
        parsed = _extract_json_object(raw_text)
        dt = time.perf_counter() - t0
        return parsed, dt


def main():
    parser = argparse.ArgumentParser(description="Quick 3-second test of VLM API client on a saved trial image.")
    parser.add_argument("--api-base", default=os.environ.get("VLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", ""))
    parser.add_argument("--api-model", default=os.environ.get("VLM_MODEL", "gpt-6.3-astra"))
    parser.add_argument("--api-wire", choices=["auto", "chat", "responses"], default="auto")
    parser.add_argument("--reasoning", default="low")
    parser.add_argument("--req-dir", type=Path, default=Path("hand_eye/exchange/request_0001"))
    args = parser.parse_args()

    if not args.api_base or not args.api_key:
        raise SystemExit("Please pass --api-base and --api-key (or set VLM_BASE_URL and VLM_API_KEY).")
    meta = json.loads((args.req_dir / "request.json").read_text(encoding="utf-8"))
    top = cv2.imread(str(args.req_dir / "top_grid.png"))
    wrist = cv2.imread(str(args.req_dir / "wrist.png"))
    client = FastVLMClient(args.api_base, args.api_key, args.api_model, wire=args.api_wire, reasoning_effort=args.reasoning)
    resp, dt = client.decide(meta, top, wrist)
    print(f"SUCCESS via wire={client._resolved_wire} in {dt:.2f}s!")
    print(json.dumps(resp, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
