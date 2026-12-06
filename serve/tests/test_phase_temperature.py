"""The phase temperature: think_temperature / answer_temperature, from the request to the engine's GEN keys."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.config import checked_sampling, hoisted_phase_temps, phase_sampling  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prompt import PHASE_KEY  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


class ThinkTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class PhaseSamplingTest(unittest.TestCase):
    def test_without_the_fields_nothing_changes(self):
        s = {"temperature": 0.7, "top_p": 0.9}
        self.assertIs(phase_sampling(s, True, 42), s)
        self.assertIs(phase_sampling(s, False, None), s)
        self.assertIsNone(phase_sampling(None, True, 42))

    def test_thinking_reply_gets_both_phases(self):
        out = phase_sampling({"temperature": 0.7, "think_temperature": 0.9, "answer_temperature": 0.6}, True, 42)
        self.assertEqual(out["temperature"], 0.6)
        self.assertEqual(out[PHASE_KEY], (0.9, 42))

    def test_absent_phase_is_the_request_temperature(self):
        out = phase_sampling({"temperature": 0.7, "think_temperature": 0.9}, True, 42)
        self.assertEqual((out["temperature"], out[PHASE_KEY]), (0.7, (0.9, 42)))
        out = phase_sampling({"temperature": 0.7, "answer_temperature": 0.6}, True, 42)
        self.assertEqual((out["temperature"], out[PHASE_KEY]), (0.6, (0.7, 42)))

    def test_no_thinking_samples_at_the_answer_temperature_only(self):
        out = phase_sampling({"temperature": 0.7, "think_temperature": 0.9, "answer_temperature": 0.6}, False, 42)
        self.assertEqual(out["temperature"], 0.6)
        self.assertNotIn(PHASE_KEY, out)
        out = phase_sampling({"temperature": 0.7, "think_temperature": 0.9}, False, None)
        self.assertEqual(out["temperature"], 0.7)
        self.assertNotIn(PHASE_KEY, out)

    def test_equal_phases_send_a_plain_temperature(self):
        out = phase_sampling({"think_temperature": 0.8, "answer_temperature": 0.8}, True, 42)
        self.assertEqual(out["temperature"], 0.8)
        self.assertNotIn(PHASE_KEY, out)

    def test_greedy_beside_sampled_is_refused(self):
        with self.assertRaises(ValueError):
            phase_sampling({"think_temperature": 0.9}, True, 42)            # no temperature: a greedy answer
        with self.assertRaises(ValueError):
            phase_sampling({"temperature": 0.7, "answer_temperature": 0}, True, 42)

    def test_a_model_without_a_single_close_token_is_refused(self):
        with self.assertRaises(ValueError):
            phase_sampling({"temperature": 0.7, "think_temperature": 0.9}, True, None)

    def test_chat_template_kwargs_are_hoisted_and_top_level_wins(self):
        req = {"chat_template_kwargs": {"think_temperature": 0.9, "answer_temperature": 0.5}, "answer_temperature": 0.6}
        up = hoisted_phase_temps(req)
        self.assertEqual((up["think_temperature"], up["answer_temperature"]), (0.9, 0.6))
        plain = {"temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}
        self.assertIs(hoisted_phase_temps(plain), plain)

    def test_out_of_range_values_are_refused(self):
        for req in ({"think_temperature": -1}, {"answer_temperature": "hot"},
                    {"chat_template_kwargs": {"think_temperature": -0.5}}):
            with self.subTest(req=req), self.assertRaises(ValueError):
                checked_sampling(req)
        checked_sampling({"think_temperature": 0.9, "chat_template_kwargs": {"answer_temperature": 0.6}})

    def test_engine_keys(self):
        self.assertEqual(ProcessEngine.sampling_keys({"temperature": 0.6, PHASE_KEY: (0.9, 42)}),
                         " temperature=0.6 think_temp=0.9 think_id=42")
        self.assertEqual(ProcessEngine.sampling_keys({"temperature": 0.6}), " temperature=0.6")
        self.assertEqual(ProcessEngine.sampling_keys({"temperature": 0, PHASE_KEY: (0.9, 42)}), "")   # greedy: never


class PhaseRequestTest(unittest.TestCase):
    def post(self, svc, body):
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            try:
                c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, r.read().decode()
            finally:
                c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_chat_request_reaches_the_engine_with_both_phases(self):
        tok = ThinkTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        svc = Service(eng, tok, TEMPLATE)
        close = tok.encode("</think>", parse_special=True)
        self.assertEqual(len(close), 1)
        msgs = [{"role": "user", "content": "hi"}]
        status, raw = self.post(svc, {"model": "basalt", "messages": msgs, "temperature": 0.7,
                                      "chat_template_kwargs": {"think_temperature": 0.9, "answer_temperature": 0.6}})
        self.assertEqual(status, 200, raw)
        sampling = eng.requests[-1][1]
        self.assertEqual(sampling["temperature"], 0.6)
        self.assertEqual(sampling[PHASE_KEY], (0.9, close[0]))
        # thinking off: the answer's temperature only
        status, raw = self.post(svc, {"model": "basalt", "messages": msgs, "temperature": 0.7,
                                      "think_temperature": 0.9, "answer_temperature": 0.6,
                                      "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(status, 200, raw)
        sampling = eng.requests[-1][1]
        self.assertEqual(sampling["temperature"], 0.6)
        self.assertNotIn(PHASE_KEY, sampling)
        # neither field: the request's sampling as before
        status, raw = self.post(svc, {"model": "basalt", "messages": msgs, "temperature": 0.7})
        self.assertEqual(status, 200, raw)
        sampling = eng.requests[-1][1]
        self.assertEqual(sampling["temperature"], 0.7)
        self.assertNotIn(PHASE_KEY, sampling)

    def test_launch_defaults_skip_a_greedy_request(self):
        tok = ThinkTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        svc = Service(eng, tok, TEMPLATE, sampling_defaults={"temperature": 0.7, "think_temperature": 0.9,
                                                             "answer_temperature": 0.6})
        msgs = [{"role": "user", "content": "hi"}]
        status, raw = self.post(svc, {"model": "basalt", "messages": msgs, "temperature": 0})
        self.assertEqual(status, 200, raw)
        sampling = eng.requests[-1][1]
        self.assertEqual(sampling["temperature"], 0)
        self.assertNotIn(PHASE_KEY, sampling)
        status, raw = self.post(svc, {"model": "basalt", "messages": msgs})
        self.assertEqual(status, 200, raw)
        self.assertEqual(eng.requests[-1][1][PHASE_KEY][0], 0.9)

    def test_greedy_beside_sampled_is_a_400(self):
        tok = ThinkTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE)
        status, raw = self.post(svc, {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                      "think_temperature": 0.9})
        self.assertEqual(status, 400, raw)


if __name__ == "__main__":
    unittest.main()
