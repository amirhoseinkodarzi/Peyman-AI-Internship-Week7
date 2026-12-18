from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


MODEL_ID = "peymanlm-1b"


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
    return str(content or "")


class Backend:
    def __init__(self, args):
        self.mock = args.mock
        self.device = None
        if self.mock:
            return
        import sentencepiece as spm
        import torch
        from peyman_llm.config import load_config
        from peyman_llm.model import PeymanLM

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config, _ = load_config(args.config)
        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        previous = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(self.device):
                self.model = PeymanLM(config)
        finally:
            torch.set_default_dtype(previous)
        checkpoint = torch.load(args.checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
        self.context_length = config.context_length
        self.step = int(checkpoint.get("step", -1))

    def generate(self, messages, max_tokens=80, temperature=0.55):
        prompt = "\n".join(f"{m.get('role', 'user')}: {message_text(m.get('content'))}" for m in messages)
        if self.mock:
            last = message_text(messages[-1].get("content")) if messages else ""
            return f"اتصال آزمایشی OpenClaw برقرار است. پیام دریافت‌شده: {last[:120]}"
        formatted = f"نقش: دستیار متخصص هوش مصنوعی\n{prompt}\nassistant:"
        ids = [self.tokenizer.bos_id(), *self.tokenizer.encode(formatted, out_type=int)]
        # PeymanLM's real context is 256 tokens. Keep room for generation.
        input_limit = max(32, self.context_length - min(max_tokens, 96) - 1)
        ids = ids[-input_limit:]
        inputs = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        output = self.model.generate(
            inputs,
            max_new_tokens=min(max_tokens, 96),
            temperature=max(float(temperature or 0.55), 0.05),
            top_k=30,
        )
        return self.tokenizer.decode(output[0, len(ids):].tolist()).strip()


class Handler(BaseHTTPRequestHandler):
    backend = None
    api_key = ""

    def log_message(self, fmt, *args):
        print("[peyman-api]", fmt % args)

    def send_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if not self.api_key:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {self.api_key}"

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {"status": "ok", "model": MODEL_ID, "mock": self.backend.mock})
        if self.path.rstrip("/") == "/v1/models":
            if not self.authorized():
                return self.send_json(401, {"error": {"message": "invalid API key"}})
            return self.send_json(200, {"object": "list", "data": [{
                "id": MODEL_ID, "object": "model", "owned_by": "peyman-ai"
            }]})
        return self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self.send_json(404, {"error": {"message": "not found"}})
        if not self.authorized():
            return self.send_json(401, {"error": {"message": "invalid API key"}})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            answer = self.backend.generate(
                body.get("messages", []),
                max_tokens=int(body.get("max_tokens") or 80),
                temperature=body.get("temperature", 0.55),
            )
            created = int(time.time())
            response_id = "chatcmpl-" + uuid.uuid4().hex[:16]
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunk = {"id": response_id, "object": "chat.completion.chunk", "created": created,
                         "model": MODEL_ID, "choices": [{"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                done = {"id": response_id, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_ID, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(done, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode("utf-8"))
                return
            payload = {"id": response_id, "object": "chat.completion", "created": created,
                       "model": MODEL_ID, "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            return self.send_json(200, payload)
        except Exception as exc:
            return self.send_json(500, {"error": {"message": str(exc), "type": type(exc).__name__}})


def main():
    parser = argparse.ArgumentParser(description="OpenAI-compatible bridge for PeymanLM")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true", help="Protocol test without loading the checkpoint")
    parser.add_argument("--checkpoint", default=os.getenv("PEYMAN_CHECKPOINT", ""))
    parser.add_argument("--config", default="configs/peyman_ai_specialist_1b.json")
    parser.add_argument("--tokenizer", default="data/tokenizer.model")
    args = parser.parse_args()
    if not args.mock and not Path(args.checkpoint).is_file():
        parser.error("--checkpoint must point to checkpoint_latest.pt (or use --mock)")
    Handler.backend = Backend(args)
    Handler.api_key = os.getenv("PEYMAN_API_KEY", "")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(json.dumps({"status": "ready", "base_url": f"http://{args.host}:{args.port}/v1",
                      "model": MODEL_ID, "mock": args.mock}, ensure_ascii=False), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
