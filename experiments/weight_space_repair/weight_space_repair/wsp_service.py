"""Durable counted practice-inference dispatch; no model or simulator import here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

from .wsp_io import atomic_json


class ForwardService:
    def __init__(self, directory, *, execution_enabled, case_catalog, budgets, backend,candidate_identity=None):
        self.directory=Path(directory)
        self.enabled=execution_enabled
        self.catalog=case_catalog
        self.budgets=budgets
        self.backend=backend
        self.candidate_identity=candidate_identity or (lambda:None)

    def dispatch(self, request_id, request):
        if self.enabled is not True:
            raise PermissionError("research execution disabled by setup contract")
        import fcntl
        self.directory.mkdir(parents=True,exist_ok=True)
        with (self.directory/".dispatch.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._dispatch(request_id,request)

    def _dispatch(self, request_id, request):
        if self.enabled is not True:
            raise PermissionError("research execution disabled by setup contract")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",request_id):
            raise ValueError("simple durable request ID required")
        allowed={"kind","model","case_ids","capture_attention"}
        if set(request)-allowed or not {"kind","model","case_ids"} <= request.keys():
            raise ValueError("unsupported forward request fields")
        kind=request["kind"]; model=request["model"]; ids=request["case_ids"]
        if kind not in {"snapshot","rollout"} or model not in {"original","edited","both"}:
            raise ValueError("unsupported kind or model")
        if not isinstance(ids,list) or not ids or len(ids)!=len(set(ids)):
            raise ValueError("nonempty unique case IDs required")
        if "capture_attention" in request and type(request["capture_attention"]) is not bool:
            raise ValueError("capture_attention must be boolean")
        if request.get("capture_attention") and kind != "snapshot":
            raise ValueError("attention capture is a bounded snapshot operation")
        for identity in ids:
            row=self.catalog.get(identity)
            if row is None or row.get("partition") != "practice" or row.get("kind") != kind:
                raise ValueError("unknown, non-practice or wrong-kind case")
        if any(type(self.budgets.get(k)) is not int or self.budgets[k]<0 for k in ("snapshot","rollout")):
            raise ValueError("explicit nonnegative policy-prediction/episode budgets required")
        cost=len(ids)*(2 if model=="both" else 1)
        payload=json.dumps(request,sort_keys=True,allow_nan=False)
        digest=hashlib.sha256(payload.encode()).hexdigest()
        candidate=self.candidate_identity()
        self.directory.mkdir(parents=True,exist_ok=True)
        record_path=self.directory/f"{request_id}.json"
        if record_path.exists():
            old=json.loads(record_path.read_text())
            if old["request_sha256"] != digest:
                raise ValueError("request ID reused with different input")
            if old.get("candidate_sha256")!=candidate:
                raise ValueError("request ID reused with a different candidate")
            if old["status"] != "complete":
                raise RuntimeError("prior request pending/failed; no automatic retry or refund")
            return old["result"]
        spent=sum(r["units"] for p in self.directory.glob("*.json")
                  if (r:=json.loads(p.read_text())).get("kind")==kind)
        if spent+cost>self.budgets[kind]:
            raise ValueError("forward budget exhausted")
        record=dict(status="dispatched",kind=kind,units=cost,request=request,request_sha256=digest,
                    candidate_sha256=candidate,
                    counting="one model x one snapshot or one episode; both costs two; failed dispatch retained")
        # Atomic exclusive intent: a single service process owns the directory.
        with record_path.open("x") as stream:
            json.dump(record,stream);stream.flush()
            import os
            os.fsync(stream.fileno())
        started=time.monotonic()
        try:
            result=self.backend(request)
            # Refuse unserializable results before reporting success.
            json.dumps(result,allow_nan=False)
            atomic_json(record_path,{**record,"status":"complete","seconds":time.monotonic()-started,"result":result})
            return result
        except BaseException as exc:
            atomic_json(record_path,{**record,"status":"failed_no_retry","seconds":time.monotonic()-started,
                                     "error":f"{type(exc).__name__}: {exc}"})
            raise
