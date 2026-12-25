"""Serve ChemDFM behind the sliver of the OpenAI API that PROBE and TRACE actually call.

WHY NOT vLLM. PROBE wants an OpenAI-compatible endpoint, and vLLM is the obvious way to get one.
But B's `quris` env holds torch 2.9.1 + transformers 5.9.0, which took a careful repair after the
rdkit/boltz dependency fight, and vLLM pins both. A 60-line shim over the transformers we already
have cannot break that stack, and the agents only ever use /v1/chat/completions and /v1/models.

WHAT IS AND IS NOT FAITHFUL. The agent logic stays exactly as its authors wrote it -- the planner,
the probe intensities, the site map, the EditManual -- and only the model behind it is ours. That
is the comparison we want: their method, our backbone, so a difference is attributable to the
method and not to GPT-4 being a better writer than a 14B chemistry model. It also means a poor
result here is NOT evidence against their paper, which used a frontier model, and must never be
reported as such.

Deliberately unimplemented: streaming, tools/function-calling, logprobs, n>1. If an agent needs
one it will fail loudly with a 400 rather than silently receiving something plausible and wrong.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOCK = threading.Lock()          # one GPU, so generation is serialised
TOK = MODEL = None
MODEL_ID = 'chemdfm'


def build_prompt(messages):
    """ChemDFM-v2.0 is Llama-architecture instruct-tuned; its template is the one shipped with the
    checkpoint. Using the tokenizer's own chat template rather than hand-rolling the turn markers,
    because getting those wrong degrades the model in a way that looks like a bad baseline."""
    try:
        return TOK.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = []
        for m in messages:
            r = m.get('role', 'user')
            tag = {'system': 'System', 'assistant': 'Assistant'}.get(r, 'Human')
            parts.append('%s: %s' % (tag, m.get('content', '')))
        parts.append('Assistant:')
        return '\n'.join(parts)


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.rstrip('/').endswith('/models'):
            self._send(200, {'object': 'list', 'data': [
                {'id': MODEL_ID, 'object': 'model', 'owned_by': 'local'}]})
        else:
            self._send(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        try:
            req = json.loads(self.rfile.read(n) or b'{}')
        except json.JSONDecodeError:
            return self._send(400, {'error': {'message': 'bad json'}})
        if not self.path.rstrip('/').endswith('/chat/completions'):
            return self._send(404, {'error': {'message': 'only /v1/chat/completions'}})
        if req.get('stream'):
            return self._send(400, {'error': {'message': 'streaming not implemented by this shim'}})
        if req.get('tools') or req.get('functions'):
            return self._send(400, {'error': {'message': 'tool calling not implemented by this shim'}})
        msgs = req.get('messages') or []
        prompt = build_prompt(msgs)
        mx = int(req.get('max_tokens') or 512)
        temp = float(req.get('temperature', 0.7) or 0.0)
        with LOCK:
            ids = TOK(prompt, return_tensors='pt').to(MODEL.device)
            with torch.no_grad():
                out = MODEL.generate(
                    **ids, max_new_tokens=mx,
                    do_sample=temp > 0, temperature=temp if temp > 0 else None,
                    top_p=float(req.get('top_p', 0.95)) if temp > 0 else None,
                    pad_token_id=TOK.pad_token_id or TOK.eos_token_id)
            txt = TOK.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True)
            pt = int(ids['input_ids'].shape[1])
            ct = int(out.shape[1]) - pt
        self._send(200, {
            'id': 'chatcmpl-local', 'object': 'chat.completion', 'created': int(time.time()),
            'model': req.get('model') or MODEL_ID,
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': txt}}],
            'usage': {'prompt_tokens': pt, 'completion_tokens': ct, 'total_tokens': pt + ct}})


def main():
    global TOK, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='OpenDFM/ChemDFM-v2.0-14B')
    ap.add_argument('--port', type=int, default=8077)
    a = ap.parse_args()
    print('loading %s ...' % a.model, flush=True)
    TOK = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    MODEL = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True).eval()
    print('ready on :%d  (model id "%s")' % (a.port, MODEL_ID), flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()


if __name__ == '__main__':
    main()
