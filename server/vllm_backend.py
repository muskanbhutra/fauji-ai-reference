"""
Generation through a vLLM server (OpenAI-style API) instead of a model loaded in the chatbot process.
Used by chatbot_server_v3.py when FAUJI_BACKEND=vllm (for example Mistral Small 3.2 served on port 8101).

  FAUJI_VLLM_URL    default http://127.0.0.1:8101/v1/chat/completions
  FAUJI_VLLM_MODEL  default mistralai/Mistral-Small-3.2-24B-Instruct-2506  (the name vLLM serves)
  FAUJI_VARIANT     label written to /health and the logs, default mistral_small_3.2_rag

stream() yields the same things as baseline_common.stream_generate: text chunks, then ("__done__", truncated),
or ("__error__", message). Greedy decoding, like the exams.
"""
import json
import os

import requests


class VLLMBackend:
    def __init__(self):
        self.url = os.environ.get("FAUJI_VLLM_URL", "http://127.0.0.1:8101/v1/chat/completions")
        self.model = os.environ.get("FAUJI_VLLM_MODEL", "mistralai/Mistral-Small-3.2-24B-Instruct-2506")
        self.variant = os.environ.get("FAUJI_VARIANT", "mistral_small_3.2_rag")
        self._tok = None
        try:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model)
        except Exception as e:
            print(f"(token counting: no tokenizer for {self.model}: {e!r}; using 1 token per 3.5 characters)")

    def count_tokens(self, text):
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False))
        return int(len(text) / 3.5) + 1

    def stream(self, messages, max_new):
        truncated = False
        try:
            with requests.post(self.url, json={"model": self.model, "messages": messages, "max_tokens": max_new,
                                               "temperature": 0, "stream": True}, stream=True, timeout=900) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if isinstance(line, bytes):
                        line = line.decode("utf-8")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choices = json.loads(data).get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        yield piece
                    if choices[0].get("finish_reason") == "length":
                        truncated = True
        except Exception as e:
            yield ("__error__", repr(e))
            return
        yield ("__done__", truncated)

    def classify(self, prompt):
        """One short answer for /skills/route: no system prompt, greedy, at most 8 new tokens."""
        try:
            r = requests.post(self.url, json={"model": self.model, "max_tokens": 8, "temperature": 0,
                                              "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            r.raise_for_status()
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:
            print(f"classify error: {e!r}")
            return ""
