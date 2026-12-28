"""Planner transport tests with a local stub. No project credential or external endpoint."""
from contextlib import redirect_stderr
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from io import StringIO
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch,Mock

from dual_agent.config import CONFIG
from dual_agent.rate_limit import post_json,LimitError
from dual_agent.reasoning import ChatPlanner
from dual_agent.system import DualAgent


def client(status,code="",headers=None,msg="sensitive text",body=None):
    c = Mock()
    r = c.getresponse.return_value
    r.status = status
    r.getheader.side_effect = (headers or {}).get
    r.read.return_value = body or json.dumps({"error":{"code":code,"message":msg}}).encode()
    return c


@patch("dual_agent.rate_limit.sleep")
class TestRetry(unittest.TestCase):
    def test_terminal(self,sleep):
        for code in ("credit_balance_exhausted","insufficient_quota","billing_hard_limit_reached",
                     "organization_spend_limit_exceeded","project_spend_limit_exceeded",
                     "api_key_spend_limit_exceeded","organization_usage_limit_exceeded"):
            c=client(429,code,{"x-request-id":"req_test","Retry-After":"2"})
            with self.assertRaisesRegex(LimitError,"额度") as err:
                post_json(lambda:c,"/",b"",{})
            self.assertIn("req_test",str(err.exception))
            self.assertNotIn("sensitive",str(err.exception))
            c.request.assert_called_once()
            c.close.assert_called_once()
        sleep.assert_not_called()

    def test_no_early_or_unwanted_retry(self,sleep):
        for c,pattern in [
            (client(429,headers={"x-should-retry":"false","Retry-After":"1"}),"禁止"),
            (client(429,headers={"Retry-After":"3600"}),"预算"),
            (client(429,"rate_limit_exceeded",msg="Request too large for model"),"单次请求"),
            (client(401),"planner_http_401")]:
            with self.assertRaisesRegex(LimitError,pattern):
                post_json(lambda:c,"/",b"",{})
            c.request.assert_called_once()
        sleep.assert_not_called()

    def test_bounded_fallback(self,sleep):
        c=client(429,headers={"Retry-After":"n/a"},body=b"proxy html")
        with patch.object(CONFIG.planner_retry,"retries",2),redirect_stderr(StringIO()):
            with self.assertRaisesRegex(LimitError,"3 次"):
                post_json(lambda:c,"/",b"",{})
        self.assertEqual(c.request.call_count,3)
        self.assertEqual(sleep.call_count,2)
        self.assertGreater(sleep.call_args_list[1].args[0],sleep.call_args_list[0].args[0])

    def test_earlier_tool_not_replayed(self,sleep):
        requests=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_POST(self):
                requests.append(self.rfile.read(int(self.headers["Content-Length"])))
                if len(requests)==2:
                    self.send_response(429)
                    self.send_header("retry-after-ms","1250")
                    self.send_header("Retry-After","25")
                    self.end_headers()
                    self.wfile.write(b'{"error":{"code":"rate_limit_exceeded"}}')
                else:
                    result=({"global_plan":["记录数值","核对结果"],
                             "steps":[{"tool":"remember","args":{"name":"saved","value":1}}],
                             "continue":True} if len(requests)==1 else {"answer":"ok"})
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"choices":[{"message":{"content":json.dumps(result)}}]}).encode())
        srv=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.addCleanup(srv.server_close)

        thread=threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(srv.shutdown)
        env={"DUAL_CHAT_URL":f"http://127.0.0.1:{srv.server_port}/chat",
             "DUAL_CHAT_MODEL":"test","DUAL_CHAT_KEY":""}
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,env), patch.object(CONFIG.monitor,"serve",False):
            with DualAgent(provider=ChatPlanner(),runs=root,monitor=True)._session(max_requests=2) as s:
                path=s.trace.path/"events.jsonl"
                self.assertEqual(s.run("remember one"),"ok")
                self.assertEqual(s.stats()["requests"],2)
                self.assertEqual(s.stats()["calls"],1)
            events=[json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual([(e["kind"],e["turn"]) for e in events if e["kind"].startswith("retry")],
                             [("retry_wait",2),("retry_sent",2)])
        self.assertEqual(len(requests),3)
        self.assertEqual(requests[1],requests[2])
        sleep.assert_called_once_with(1.25)
