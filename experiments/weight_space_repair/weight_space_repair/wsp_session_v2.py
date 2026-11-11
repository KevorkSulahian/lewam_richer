"""Version 2: complete native outcomes before optional diagnostic details.

Native Codex tools stay disabled. Python and forward blocks are executed only by
our kernel/service. Setup contracts cannot run this driver.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import uuid
import subprocess

from .checkpoints import sha256_file
from .llm_harness import HARNESS_DIR,parse_codex_events,run_proposer
from .wsp_io import atomic_json
from .wsp_store import patch_identity

STARTUP_NOTICE=("Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
                "enable `features.code_mode_host` and install `codex-code-mode-host`.")


def audit_turn(stdout):
    events=parse_codex_events(stdout)
    if (not events["tool_free"] or events["event_types"].get("turn.failed") or events["event_types"].get("error")
            or events["event_types"].get("turn.started")!=1 or len(events["item_errors"])>1):
        raise ValueError("incomplete, malformed, tool-using or failed turn")
    rows=[json.loads(line) for line in stdout.splitlines() if line.strip()]
    starts=[i for i,r in enumerate(rows) if r.get("type")=="turn.started"]
    for i,row in enumerate(rows):
        if row.get("item",{}).get("type")=="error":
            if row["item"].get("message")!=STARTUP_NOTICE or len(starts)!=1 or i>=starts[0]:
                raise ValueError("genuine error or unexpected startup notice")
    if any("rerout" in r.get("type","").lower() for r in rows):
        raise ValueError("model reroute is forbidden")
    threads=[r["thread_id"] for r in rows if r.get("type")=="thread.started"]
    if len(threads)!=1:
        raise ValueError("exactly one recorded conversation identity required")
    try:
        uuid.UUID(threads[0])
    except (ValueError,TypeError,AttributeError) as exc:
        raise ValueError("conversation identity must be an exact UUID") from exc
    return {**events,"thread_id":threads[0]}


def parse_action(text):
    blocks=re.findall(r"```(python|forward)\s*\n([\s\S]*?)```",text)
    if not blocks:
        if "```" in text:
            raise ValueError("unknown or incomplete fenced action")
        return "final",text
    if len(blocks)!=1:
        raise ValueError("exactly one action per turn required")
    kind,body=blocks[0]
    match=re.fullmatch(r"\s*```(?:python|forward)\s*\n[\s\S]*?```\s*",text)
    if not match:
        raise ValueError("action must be one fenced block; hypothesis goes in first code comment")
    return kind,body


class CodexTransport:
    def __init__(self,home,*,timeout=900):
        self.home=Path(home).resolve();self.timeout=timeout

    def complete(self,prompt,thread_id=None):
        if sha256_file(self.home/"config.toml")!=sha256_file(HARNESS_DIR/"codex_config.toml"):
            raise ValueError("private no-tools config differs from inspected source")
        if sha256_file(self.home/"instructions_neutral.md")!=sha256_file(HARNESS_DIR/"instructions_neutral.md"):
            raise ValueError("private neutral instructions differ from inspected source")
        version=subprocess.run(("codex","--version"),capture_output=True,text=True,timeout=10,check=True).stdout.strip()
        prefix=("codex","exec") if thread_id is None else ("codex","exec","resume")
        options=("--strict-config","--skip-git-repo-check","--json","-m","gpt-6-astra",
                 "-c",'model_reasoning_effort="max"')
        command=prefix+options+((thread_id,"-") if thread_id else ("-",))
        # No --ephemeral: later turns resume this exact saved UUID, never --last.
        raw=run_proposer(prompt,command=command,codex_home=self.home,timeout=self.timeout)
        return {**raw,"command":list(command),"codex_version":version,
            "config_sha256":sha256_file(self.home/"config.toml"),
            "instructions_sha256":sha256_file(self.home/"instructions_neutral.md")}


def run_session(contract,output,*,prompt,kernel,service,transport):
    if contract.get('feedback_protocol') != 'complete_outcomes_v1':
        raise PermissionError('new outcome-complete feedback contract required; legacy runs unchanged')
    if contract.get("execution_enabled") is not True or contract.get("status")!="authorized_frozen":
        raise PermissionError("setup only; a separately frozen execution contract is required")
    from .wsp_api import ResponsesTransport
    api = contract.get("transport") == "openai_responses"
    if isinstance(transport, ResponsesTransport) and not api:
        raise ValueError("API transport requires explicit API contract")
    if api:
        if not isinstance(transport, ResponsesTransport) or contract.get("paid_cap_usd") != transport.budget.cap:
            raise ValueError("API transport and frozen spend cap must match")
    elif contract.get("paid_cap_usd")!=0:
        raise ValueError("subscription driver has no paid backend")
    if contract.get("prompt_sha256")!=hashlib.sha256(prompt.encode()).hexdigest():
        raise ValueError("prompt not bound to execution contract")
    turns=contract["max_llm_turns"]
    if type(turns) is not int or turns<1:
        raise ValueError("explicit positive turn budget required")
    minimum=contract.get("minimum_native_validation_episodes")
    if type(minimum) is not int or minimum<1:
        raise ValueError("positive minimum edited-policy native validation required")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/"intent.json",contract)
    thread=None;message=prompt
    # Completed/pending turn records are never implicitly repeated. Recovery of a
    # whole interrupted session requires deliberate inspection, not this fresh-run API.
    for index in range(1,turns+1):
        directory=output/f"turn_{index:04d}";directory.mkdir()
        (directory/"prompt.txt").write_text(message)
        atomic_json(directory/"intent.json",dict(status="dispatched",thread_id=thread,
            model="gpt-6-astra",effort="max",prompt_sha256=sha256_file(directory/"prompt.txt")))
        try:
            raw=transport.complete(message,thread)
            atomic_json(directory/"raw.json",raw)
            if raw["returncode"]:
                raise RuntimeError("CLI failed; outcome may be uncertain, no automatic retry")
            if api:
                from .wsp_api import audit_response
                audit=audit_response(raw["response"])
            else:
                audit=audit_turn(raw["stdout"])
            if not api and thread is not None and audit["thread_id"]!=thread:
                raise ValueError("conversation identity changed")
            thread=audit["thread_id"]
            atomic_json(directory/"audit.json",{k:v for k,v in audit.items() if k!="text"})
            (directory/"reply.txt").write_text(audit["text"])
            if contract.get("allow_json_forward") is True:
                from .calibration_format import parse_calibration_action
                kind,body=parse_calibration_action(audit["text"],allow_json_forward=True)
            else:
                kind,body=parse_action(audit["text"])
            if kind=="final":
                current=patch_identity(kernel.submission) if kernel.submission is not None else None
                completed=[json.loads(p.read_text()) for p in service.directory.glob("*.json")]
                episodes=sum(len(r["request"]["case_ids"]) for r in completed
                    if r.get("status")=="complete" and r.get("kind")=="rollout"
                    and r.get("candidate_sha256")==current
                    and r["request"]["model"] in {"edited","both"})
                if contract.get("require_paired_native_validation"):
                    episodes=len({case for r in completed
                        if r.get("status")=="complete" and r.get("kind")=="rollout"
                        and r.get("candidate_sha256")==current and r["request"]["model"]=="both"
                        for case in r["request"]["case_ids"]})
                if kernel.submission is None or episodes<minimum:
                    raise ValueError("final reply lacks a validated patch or required native validation")
                atomic_json(output/"completion.json",dict(status="submitted",turns=index,thread_id=thread,
                    patch=str(kernel.submission),patch_manifest_sha256=sha256_file(kernel.submission/"manifest.json"),
                    candidate_sha256=current,
                    edited_policy_validation_episodes=episodes,
                    interpretation="submission recorded; task-success evaluation still required"))
                return body
            if kind=="python":
                result=kernel.run(body)
            else:
                request=json.loads(body)
                request_id=f"turn_{index:04d}"
                result=service.dispatch(request_id,request)
            atomic_json(directory/"result.json",result)
            # A transcript gives access to saved result arrays via read_result,
            # and compact output; it never includes sealed evaluation outcomes.
            cap=contract.get("feedback_character_limit",10000)
            if kind == 'forward' and request['kind'] == 'rollout' and not result.get('inference_dispatched') is False:
                from .feedback_delivery import render_rollout_feedback
                receipt=json.loads((service.directory/f'{request_id}.json').read_text())
                if receipt['status'] != 'complete' or receipt['request'] != request or receipt['result'] != result:
                    raise ValueError('completed forward receipt does not bind feedback')
                message=render_rollout_feedback(request,result,
                    candidate_sha256=receipt['candidate_sha256'],maximum_characters=cap)
                atomic_json(directory/'feedback_delivery.json',dict(
                    protocol='complete_outcomes_v1',characters=len(message),
                    candidate_sha256=receipt['candidate_sha256'],case_ids=request['case_ids'],
                    message_sha256=hashlib.sha256(message.encode()).hexdigest()))
            else:
                message=json.dumps(result,sort_keys=True,allow_nan=False)
                if len(message)>cap:
                    message=json.dumps(dict(status="output_truncated",excerpt=message[:cap],
                        note="Non-rollout detail truncated; inspect permitted saved arrays. Native outcome summaries are never truncated."))
        except BaseException as exc:
            atomic_json(directory/"failure.json",dict(status="stopped_no_retry",error=f"{type(exc).__name__}: {exc}"))
            raise
    atomic_json(output/"budget_stop.json",dict(status="turn_budget_exhausted_no_submission",thread_id=thread))
    raise RuntimeError("turn budget exhausted; no final submission")
