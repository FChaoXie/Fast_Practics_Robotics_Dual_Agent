"""Bounded retries for non-streaming planning, never replaying a tool batch."""
import socket
import ssl
import http.client
from email.utils import parsedate_to_datetime
import json
import math
import random
import re
import sys
from time import sleep, time

from .config import CONFIG
from .monitor import current


class LimitError(ValueError):
    pass


def _header(reply,key):
    value = reply.getheader(key)
    return value.strip() if isinstance(value,str) else ""


def _delay(reply):
    for name,scale in (("retry-after-ms",.001),("Retry-After",1.)):
        text = _header(reply,name)
        if not text:
            continue
        try:
            seconds = float(text)*scale
        except ValueError:
            if scale!=1:
                continue
            try:
                seconds = max(0.,parsedate_to_datetime(text).timestamp()-time())
            except (ValueError,TypeError,OverflowError,OSError):
                continue
        if math.isfinite(seconds) and seconds>=0:
            return seconds
    return None


def _label(value):
    if (isinstance(value,str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}",value)
            and not value.lower().startswith(("sk-","bearer"))):
        return value
    return ""


def _diagnose(reply):
    # Never echo a response body, prompt, credential or arbitrary server message.
    try:
        data = json.loads(reply.read(32768))
    except (ValueError,TypeError,UnicodeError,RecursionError):
        data = {}
    error = data.get("error",data) if isinstance(data,dict) else {}
    if not isinstance(error,dict):
        error = {"message":error}
    code = _label(error.get("code"))
    kind = _label(error.get("type"))
    text = " ".join((code,kind,str(error.get("message","")))).lower()
    rid = _label(_header(reply,"x-request-id"))
    note = " · ".join(dict.fromkeys(s for s in ("planner_http_429",code,kind,
                           "请求 ID "+rid if rid else "") if s))
    reason = ""
    if any(x in text for x in ("insufficient_quota","credit_balance_exhausted",
            "spend_limit_exceeded","billing_hard_limit","usage_limit_exceeded",
            "exceeded your current quota","insufficient balance","insufficient credits",
            "billing_not_active","quota_exceeded","余额不足","额度不足")):
        reason = "额度或计费限制，请核对 API 项目余额、用量和支出上限"
    elif "request too large" in text or "request_too_large" in text or "too many tokens in" in text:
        reason = "单次请求超限，请缩小上下文、图片或输出 token 预算"
    elif "tokens per min" in text or kind=="tokens":
        note += " · 每分钟 token 限流"
    elif "requests per min" in text or kind=="requests":
        note += " · 每分钟请求数限流"
    elif code in ("slow_down","rate_limit_exceeded") or kind=="rate_limit_error":
        note += " · 服务限流"
    else:
        note += " · 服务未提供可识别的限流原因"
    if not reason and _header(reply,"x-should-retry").lower()=="false":
        reason = "服务端明确禁止重试"
    return note,reason,_delay(reply)


def post_json(connect,path,payload,headers):
    cfg = CONFIG.planner_retry
    waited = 0.
    backoff = cfg.base_delay_s
    trace = current.get()
    for attempt in range(1,cfg.retries+2):
        if attempt>1 and trace:
            trace.emit("retry_sent",attempt=attempt)
        client = None
        try:
            client = connect()
            client.request("POST",path,payload,headers)
            response = client.getresponse()
            if response.status==200:
                return json.loads(response.read(262144))
            if response.status==429:
                note,reason,hint = _diagnose(response)
            elif response.status in (408,500,502,503,504):
                note = "planner_http_"+str(response.status)
                hint = _delay(response)
                reason = "服务端明确禁止重试" if _header(response,"x-should-retry").lower()=="false" else ""
            else:
                raise LimitError("planner_http_"+str(response.status))
        except (ConnectionError,socket.gaierror,TimeoutError,ssl.SSLEOFError,
                ssl.SSLZeroReturnError,http.client.IncompleteRead) as exc:
            note,reason,hint = "planner_connect_"+type(exc).__name__,"",None
        except ssl.SSLError as exc:
            if isinstance(exc,ssl.SSLCertVerificationError) or getattr(exc,"reason",None) not in {
                    "UNEXPECTED_EOF_WHILE_READING","TLSV1_ALERT_INTERNAL_ERROR"}:
                raise
            note,reason,hint = "planner_connect_"+type(exc).__name__,"",None
        finally:
            if client is not None:
                client.close()
        if reason:
            raise LimitError(f"{note} · {reason}，未继续重试")
        if attempt>cfg.retries:
            raise LimitError(f"{note} · 本轮 HTTP 已尝试 {attempt} 次，已达上限")
        delay = max(.1,hint) if hint is not None else backoff*random.uniform(1,1.25)
        if delay > cfg.total_wait_s-waited:
            raise LimitError(f"{note} · 需等待 {delay:.2f} 秒，超过本轮剩余等待预算，未提前重试")
        message = f"{note} · 等待 {delay:.2f} 秒后重试 {attempt}/{cfg.retries}"
        print(message,file=sys.stderr,flush=True)
        if trace:
            trace.emit("retry_wait",attempt=attempt,delay_s=round(delay,3),message=message)
        sleep(delay)
        waited += delay
        backoff = min(2*backoff,30.)
