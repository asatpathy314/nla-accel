"""client_timed against a mock SGLang server; request body must be byte-identical
to what the released NLAClient sends."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import client_timed as ct  # noqa: E402
from client_timed import nla  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


class _Handler(BaseHTTPRequestHandler):
    bodies: list[bytes] = []
    canned: dict = {}

    def do_POST(self):  # noqa: N802
        n = int(self.headers["Content-Length"])
        _Handler.bodies.append(self.rfile.read(n))
        out = json.dumps(_Handler.canned).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    _Handler.bodies = []
    _Handler.canned = json.loads((FIXTURES / "generate_response.json").read_text())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


class _StubTok:
    """Tokenizes any prompt to a fixed id sequence with one valid injection site."""
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [5, 6, 29, 99, 522, 7, 8]


def _stub_client(url: str) -> "nla.NLAClient":
    c = nla.NLAClient.__new__(nla.NLAClient)
    c.tokenizer = _StubTok()
    c.cfg = nla.NLAConfig(d_model=16, injection_char="x", injection_token_id=99,
                          injection_left_neighbor_id=29, injection_right_neighbor_id=522,
                          actor_prompt_template="<concept>{injection_char}</concept>",
                          injection_scale=150.0)
    torch.manual_seed(0)
    c.embed = torch.nn.Embedding(600, 16).to(torch.bfloat16).requires_grad_(False)
    c.embed_scale = 1.0
    c.sglang_url = url
    c._http = httpx.Client(timeout=10)
    return c


def test_body_byte_identical_to_released(server):
    c = _stub_client(server)
    v = np.random.default_rng(0).standard_normal(16).astype(np.float32)
    released_text = c.generate(v)            # released path
    row = ct.timed_generate(c, v)            # timed path
    assert len(_Handler.bodies) == 2
    assert _Handler.bodies[0] == _Handler.bodies[1]
    assert row["body_bytes"] == len(_Handler.bodies[0])
    assert row["explanation"] == released_text


def test_body_contents(server):
    c = _stub_client(server)
    v = np.ones(16, dtype=np.float32)
    ct.timed_generate(c, v)
    body = json.loads(_Handler.bodies[0])
    assert set(body) == {"input_embeds", "sampling_params"}       # no input_ids
    assert body["sampling_params"] == ct.DEFAULT_SAMPLING
    emb = np.array(body["input_embeds"], dtype=np.float32)
    assert emb.shape == (7, 16)
    assert np.isclose(np.linalg.norm(emb[3]), 150.0, rtol=1e-4)  # injected row


def test_row_fields_and_timer_sum(server):
    c = _stub_client(server)
    row = ct.timed_generate(c, np.ones(16, dtype=np.float32))
    parts = sum(row[k] for k in ("embed_ms", "serialize_ms", "http_ms", "parse_ms", "extract_ms"))
    assert abs(parts - row["total_ms"]) < 0.05
    assert row["has_tags"] and row["meta_info"]["prompt_tokens"] == 125
    assert row["wall_recv"] >= row["wall_send"]
    json.dumps(row)  # serializable


def test_load_rows_subset_order(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    n, d = 6, 4
    flat = np.arange(n * d, dtype=np.float32)
    t = pa.table({
        "activation_vector": pa.FixedSizeListArray.from_arrays(pa.array(flat), d),
        "doc_id": [0, 0, 1, 1, 2, 2], "position": list(range(n)),
        "token_text": list("abcdef"), "subset_order": [-1, 1, 0, -1, 2, -1],
    })
    p = tmp_path / "a.parquet"
    pq.write_table(t, p)
    vecs, meta = ct.load_rows(str(p), subset_only=True)
    assert vecs.shape == (3, d)
    assert meta["token_text"] == ["c", "b", "e"]
    vecs, _ = ct.load_rows(str(p), subset_only=False)
    assert vecs.shape == (n, d)
