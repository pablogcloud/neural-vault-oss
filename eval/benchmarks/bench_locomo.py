"""Benchmark 4: LoCoMo Long-Term Multi-Session Conversational Memory Benchmark.

Evaluates Neural Vault on the public snap-research/locomo dataset (locomo10.json:
10 multi-session conversations, 1,540 answerable questions across Categories 1-4):
  - Category 1: Multi-hop reasoning (282 Qs)
  - Category 2: Temporal reasoning (321 Qs)
  - Category 3: Open-domain / commonsense inference (96 Qs)
  - Category 4: Single-hop factual recall (841 Qs)

Methodology (strict Cognitum / Zep parity):
  1. Ingest ONLY raw conversation turns (speaker, text, photo caption if present,
     and session date_time) into an isolated Neural Vault SQLite DB — never using
     LoCoMo's pre-authored gold summaries/observations.
  2. Link sequential turns via Neural Vault 'precedes' synaptic edges.
  3. Retrieve via Neural Vault hybrid /search/v2 (BM25 + all-MiniLM-L6-v2 cosine +
     synaptic reranking) + 1-hop 'precedes' neighbor context expansion, strictly
     capped at <= 1,024 o200k_base tokens per question.
  4. Report deterministic Evidence Recall@1024, Token-F1, Exact Match, and
     optional LLM-as-a-Judge accuracy (via local LiteLLM or OpenAI-compatible API).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sqlite3
import string
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from fastapi.testclient import TestClient

from brain.main import app
from brain.utils.embeddings import build_embed_text
from brain.utils.temporal_grounding import ground_relative_dates, parse_anchor_date
from eval.benchmarks.common import (
    CACHE_DIR,
    count_tokens,
    env_metadata,
    insert_link,
    insert_note,
    isolated_vault,
    latency_summary,
    open_write_conn,
    sha256_file,
    truncate_to_tokens,
)

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_CACHE = CACHE_DIR / "locomo10.json"
_PROMPT_VERSION = "v2-strict-em"

CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
}

PUBLISHED_BASELINES = {
    "cognitum_original_cognition": {"overall_pct": 50.3, "budget_tokens": 1024, "note": "Shipped product (lamlab.ai/cognitum)"},
    "zep": {"overall_pct": 64.5, "budget_tokens": 1024, "note": "Published LoCoMo Cat 1-4"},
    "cognitum_alexander_experimental": {"overall_pct": 66.3, "budget_tokens": 1024, "note": "Unshipped experimental system"},
    "hindsight": {"overall_pct": 15.5, "budget_tokens": 1024, "note": "Published comparison baseline"},
}


def ensure_locomo_dataset(path: Path = LOCOMO_CACHE) -> Tuple[List[Dict[str, Any]], str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        try:
            urllib.request.urlretrieve(LOCOMO_URL, str(tmp))
            # Validate JSON before installing into cache so partial downloads never poison future runs.
            json.loads(tmp.read_text(encoding="utf-8"))
            tmp.replace(path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, sha256_file(path)


def _session_numbers(conv: Dict[str, Any]) -> List[int]:
    nums: List[int] = []
    for k in conv.keys():
        m = re.fullmatch(r"session_(\d+)", k)
        if m:
            nums.append(int(m.group(1)))
    return sorted(nums)


def _normalize_answer(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = _normalize_answer(prediction).split()
    gold_toks = _normalize_answer(ground_truth).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def exact_match(prediction: str, ground_truth: str) -> float:
    """Strict normalized exact equality (never substring match, so contradictions cannot pass)."""
    p = _normalize_answer(prediction)
    g = _normalize_answer(ground_truth)
    if not p or not g:
        return 0.0
    return 1.0 if p == g else 0.0


def _call_chat_llm(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 80,
    timeout: float = 45.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def _answer_question(
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    context: str,
) -> str:
    system_prompt = (
        "You answer questions using ONLY the provided conversation memory excerpts. "
        "Be concise (a short phrase, list of items, date, name, or 1 sentence). "
        "CRITICAL TEMPORAL RULE: Every excerpt starts with its conversation timestamp "
        "in brackets like [1:56 pm on 8 May, 2023]. Whenever a question asks WHEN an "
        "event happened, ALWAYS convert relative time words ('yesterday', 'last week', "
        "'last year', 'next month', 'this month', 'two days ago', 'last Sunday') into "
        "an absolute calendar date, month, or year using that bracketed timestamp. "
        "NEVER answer with unresolved relative words like 'last year', 'next month', "
        "'this month', or 'last week' alone. "
        "When a question asks for multiple items (such as activities, books, places, or "
        "interests), list EVERY relevant item mentioned across ALL excerpts. "
        "Do not add preamble or explanation."
    )
    user_prompt = f"Memory excerpts:\n{context}\n\nQuestion: {question}\nConcise answer:"
    return _call_chat_llm(base_url, api_key, model, system_prompt, user_prompt, max_tokens=96)


def _judge_answer(
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    gold_answer: str,
    predicted_answer: str,
) -> bool:
    system_prompt = (
        "You are an impartial factual equivalence judge for the LoCoMo conversational memory benchmark. "
        "Compare the Predicted Answer against the Gold Answer for the given Question. "
        "Mark CORRECT if the Predicted Answer is factually consistent with the Gold Answer and "
        "answers the question accurately, including: "
        "(1) equivalent date formats or equivalent date ranges (e.g., 'May 7, 2023' == '7 May 2023', "
        "or 'June 2, 2023' == 'The week before 9 June 2023', or 'May 2023' when gold is 'May 2023'); "
        "(2) minor phrasing differences, synonyms, or concise core answers that match the gold meaning; "
        "(3) Yes/No agreement on open-domain likelihood questions when the core reasoning does not contradict gold. "
        "Mark WRONG if the predicted answer gives the wrong date/year/entity, misses most items in a multi-item list, "
        "says 'not specified' / 'unknown' when gold has an answer, or contradicts the gold answer. "
        "Reply with ONLY one word: CORRECT or WRONG."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"Gold Answer: {gold_answer}\n"
        f"Predicted Answer: {predicted_answer}\n"
        f"Verdict (CORRECT or WRONG):"
    )
    raw = _call_chat_llm(base_url, api_key, model, system_prompt, user_prompt, max_tokens=10)
    upper = raw.upper().strip()
    return upper.startswith("CORRECT") and "WRONG" not in upper[:12]


def _parse_dia_order(dia_id: str) -> Tuple[int, int]:
    m = re.match(r"D(\d+):(\d+)", str(dia_id or ""))
    if m:
        return int(m.group(1)), int(m.group(2))
    return (9999, 9999)


def _ingest_conversation(
    conv: Dict[str, Any],
    ctx: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Ingest raw dialog turns of one LoCoMo conversation into the isolated Vault DB."""
    conn = open_write_conn(ctx["db_path"], has_sqlite_vec=ctx["has_sqlite_vec"])
    turns_by_id: Dict[str, Dict[str, Any]] = {}
    session_nums = _session_numbers(conv)

    for s_num in session_nums:
        turns = conv.get(f"session_{s_num}") or []
        date_time = str(conv.get(f"session_{s_num}_date_time") or f"Session {s_num}")
        anchor_date = parse_anchor_date(date_time)
        prev_id: Optional[str] = None
        for idx, turn in enumerate(turns, start=1):
            dia_id = str(turn.get("dia_id") or f"D{s_num}:{idx}")
            speaker = str(turn.get("speaker") or "Speaker")
            raw_text = str(turn.get("text") or "").strip()
            text = ground_relative_dates(raw_text, anchor_date)
            caption = str(turn.get("blip_caption") or "").strip()
            if caption:
                full_line = f"{speaker}: {text} [Photo: {caption}]"
            else:
                full_line = f"{speaker}: {text}"
            title = f"[{date_time}] {speaker} ({dia_id})"
            body = f"[{date_time}] {full_line}"
            emb = ctx["embed"](build_embed_text(title, body))
            insert_note(
                conn,
                note_id=dia_id,
                title=title,
                body=body,
                category="finding",
                tags=[f"speaker:{speaker.lower()}", f"session:{s_num}", "kind:finding"],
                provenance="locomo-ingest",
                embedding=emb,
                vec_index=ctx["vec_index"],
                has_sqlite_vec=ctx["has_sqlite_vec"],
            )
            if prev_id is not None:
                insert_link(conn, prev_id, dia_id, "precedes", strength=0.85, provenance="manual")
            turns_by_id[dia_id] = {
                "dia_id": dia_id,
                "session": s_num,
                "date_time": date_time,
                "speaker": speaker,
                "text": full_line,
                "formatted": f"[{date_time}] {full_line}",
            }
            prev_id = dia_id

    conn.commit()
    conn.close()
    return turns_by_id


def _expand_precedes_neighbors(
    db_path: Path, seed_ids: Sequence[str], max_seeds: int = 8
) -> Dict[str, List[str]]:
    """Fetch 1-hop sequential ('precedes') dialog neighbors from Neural Vault's links table."""
    seeds = list(seed_ids)[:max_seeds]
    if not seeds:
        return {}
    conn = sqlite3.connect(str(db_path))
    ph = ",".join("?" for _ in seeds)
    rows = conn.execute(
        f"""SELECT source_id, target_id FROM links
            WHERE relation = 'precedes'
              AND (source_id IN ({ph}) OR target_id IN ({ph}))""",
        tuple(seeds) * 2,
    ).fetchall()
    conn.close()
    adj: Dict[str, List[str]] = defaultdict(list)
    for src, dst in rows:
        adj[src].append(dst)
        adj[dst].append(src)
    return adj


def _retrieve_budgeted_context(
    client: TestClient,
    db_path: Path,
    turns_by_id: Dict[str, Dict[str, Any]],
    question: str,
    *,
    token_budget: int = 1024,
    search_limit: int = 28,
) -> Tuple[str, List[str], int, float]:
    """Retrieve Vault evidence + 1-hop precedes neighbors strictly within *token_budget* tokens.

    Packs top diverse direct hits first (for multi-hop cross-session coverage),
    then spends remaining token budget on 1-hop 'precedes' dialog neighbors
    around the top hits so conversational follow-ups and date references stay intact.
    """
    t0 = time.perf_counter()
    resp = client.post(
        "/search/v2",
        json={
            "query": question,
            "limit": search_limit,
            "strict_match": False,
            "record_ledger": False,
        },
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resp.status_code == 200, resp.text
    hits = resp.json().get("results") or []
    ranked_ids = [h["note_id"] for h in hits if h["note_id"] in turns_by_id]

    adj = _expand_precedes_neighbors(db_path, ranked_ids, max_seeds=12)
    candidate_order: List[str] = []
    seen: Set[str] = set()

    # Phase A: Top 18 direct hits first (cross-session multi-hop coverage)
    for nid in ranked_ids[:18]:
        if nid not in seen:
            seen.add(nid)
            candidate_order.append(nid)
    # Phase B: 1-hop precedes neighbors of top 4 hits (conversational continuity)
    for nid in ranked_ids[:4]:
        for nb in sorted(adj.get(nid, ()), key=_parse_dia_order):
            if nb in turns_by_id and nb not in seen:
                seen.add(nb)
                candidate_order.append(nb)
    # Phase C: Remaining ranked direct hits and their neighbors
    for nid in ranked_ids[18:]:
        if nid not in seen:
            seen.add(nid)
            candidate_order.append(nid)
    for nid in ranked_ids[4:8]:
        for nb in sorted(adj.get(nid, ()), key=_parse_dia_order):
            if nb in turns_by_id and nb not in seen:
                seen.add(nb)
                candidate_order.append(nb)

    selected: List[str] = []
    used_tokens = 0
    for nid in candidate_order:
        line = turns_by_id[nid]["formatted"]
        line_tokens, _ = count_tokens(line + "\n")
        if used_tokens + line_tokens > token_budget:
            if not selected:
                # Truncate an oversized first turn so it still fits within budget.
                selected.append(nid)
                used_tokens = token_budget
                break
            continue
        selected.append(nid)
        used_tokens += line_tokens

    # Order selected turns chronologically so temporal reasoning resolves dates cleanly.
    selected_chrono = sorted(selected, key=_parse_dia_order)
    # Build final context strictly within token_budget and keep included_ids synchronized
    # with the exact turns that actually reach the reader.
    final_lines: List[str] = []
    included_ids: List[str] = []
    for nid in selected_chrono:
        candidate_lines = [*final_lines, turns_by_id[nid]["formatted"]]
        candidate_text = "\n".join(candidate_lines)
        ctoks, _ = count_tokens(candidate_text)
        if ctoks <= token_budget:
            final_lines = candidate_lines
            included_ids.append(nid)
        elif not final_lines:
            final_lines = [truncate_to_tokens(turns_by_id[nid]["formatted"], token_budget)]
            included_ids.append(nid)
            break
    context = "\n".join(final_lines)
    actual_tokens, _ = count_tokens(context)

    return context, included_ids, actual_tokens, elapsed_ms


def run_benchmark(
    *,
    embed_mode: str = "onnx",
    token_budget: int = 1024,
    max_conversations: Optional[int] = None,
    max_questions: Optional[int] = None,
    llm_base_url: Optional[str] = None,
    llm_api_key: str = "local",
    reader_model: Optional[str] = None,
    judge_model: Optional[str] = None,
    concurrency: int = 4,
    retrieval_only: bool = False,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    data, dataset_sha = ensure_locomo_dataset()
    convs = data[:max_conversations] if max_conversations else data

    # Load any prior checkpoint entries keyed by (qid, config_fingerprint)
    # so changing reader/judge/budget/retrieved context never reuses stale verdicts.
    cached_llm: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                ckey = row.get("cache_key")
                if ckey:
                    cached_llm[ckey] = row
            except Exception:
                continue

    embed_backend = ""
    vector_backend = ""
    all_records: List[Dict[str, Any]] = []
    retrieval_latencies: List[float] = []
    token_counts: List[int] = []
    q_counter = 0

    for c_idx, sample in enumerate(convs):
        if max_questions is not None and q_counter >= max_questions:
            break
        conv = sample["conversation"]
        qa_list = [qa for qa in sample["qa"] if int(qa.get("category", 0)) in CATEGORY_NAMES]
        if max_questions is not None:
            qa_list = qa_list[: max(0, max_questions - q_counter)]

        with isolated_vault(embed_mode=embed_mode) as ctx:
            embed_backend = ctx["embed_backend"]
            vector_backend = ctx["vector_backend"]
            turns_by_id = _ingest_conversation(conv, ctx)
            client = TestClient(app)

            for qa_idx, qa in enumerate(qa_list):
                qid = f"c{c_idx}:q{qa_idx}"
                q_counter += 1
                cat = int(qa["category"])
                question = str(qa["question"])
                gold = str(qa.get("answer") or "")
                raw_ev = qa.get("evidence") or []
                # LoCoMo evidence entries may be semicolon-, comma-, or space-separated IDs (e.g. "D1:3 D1:4")
                gold_ev: Set[str] = set()
                for item in raw_ev:
                    s_item = str(item)
                    matched_ids = re.findall(r"D\d+:\d+", s_item)
                    if matched_ids:
                        gold_ev.update(matched_ids)
                    else:
                        for part in re.split(r"[;,\s]+", s_item):
                            p = part.strip()
                            if p:
                                gold_ev.add(p)

                context, selected_ids, ctx_tokens, lat_ms = _retrieve_budgeted_context(
                    client,
                    ctx["db_path"],
                    turns_by_id,
                    question,
                    token_budget=token_budget,
                )
                retrieval_latencies.append(lat_ms)
                token_counts.append(ctx_tokens)

                sel_set = set(selected_ids)
                ev_hits = len(gold_ev & sel_set)
                ev_recall = (ev_hits / len(gold_ev)) if gold_ev else 1.0
                ev_any = 1.0 if (not gold_ev or ev_hits > 0) else 0.0

                all_records.append(
                    {
                        "qid": qid,
                        "conv_idx": c_idx,
                        "category": cat,
                        "category_name": CATEGORY_NAMES[cat],
                        "question": question,
                        "gold_answer": gold,
                        "gold_evidence": sorted(gold_ev),
                        "selected_ids": selected_ids,
                        "context": context,
                        "context_tokens": ctx_tokens,
                        "evidence_recall": ev_recall,
                        "evidence_any_hit": ev_any,
                        "retrieval_latency_ms": round(lat_ms, 2),
                    }
                )

    # Optional LLM answer + judge pass (parallelized + checkpointed)
    llm_enabled = bool(not retrieval_only and llm_base_url and reader_model)
    judge_m = judge_model or reader_model

    if llm_enabled:
        def _cache_key(rec: Dict[str, Any]) -> str:
            h = hashlib.sha256(
                json.dumps(
                    [
                        rec["qid"],
                        rec["question"],
                        rec["gold_answer"],
                        str(llm_base_url),
                        str(reader_model),
                        str(judge_m),
                        _PROMPT_VERSION,
                        int(token_budget),
                        rec["context"],
                    ],
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()[:16]
            return f"{rec['qid']}:{h}"

        if checkpoint_path:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_lock = threading.Lock()

        def _eval_one(rec: Dict[str, Any]) -> Dict[str, Any]:
            ckey = _cache_key(rec)
            rec["_cache_key"] = ckey
            if ckey in cached_llm:
                prev = cached_llm[ckey]
                rec["predicted_answer"] = prev["predicted_answer"]
                rec["token_f1"] = prev["token_f1"]
                rec["exact_match"] = prev["exact_match"]
                rec["judge_correct"] = prev["judge_correct"]
                return rec
            pred = _answer_question(
                str(llm_base_url),
                llm_api_key,
                str(reader_model),
                rec["question"],
                rec["context"],
            )
            f1 = token_f1(pred, rec["gold_answer"])
            em = exact_match(pred, rec["gold_answer"])
            # Fast-path ONLY strict normalized exact equality; everything else goes to the judge.
            if em >= 1.0:
                judged = True
            else:
                judged = _judge_answer(
                    str(llm_base_url),
                    llm_api_key,
                    str(judge_m),
                    rec["question"],
                    rec["gold_answer"],
                    pred,
                )
            rec["predicted_answer"] = pred
            rec["token_f1"] = round(f1, 4)
            rec["exact_match"] = round(em, 4)
            rec["judge_correct"] = bool(judged)
            if checkpoint_path:
                # Persist inside worker so in-flight completions are never dropped if a sibling fails.
                with ckpt_lock:
                    with checkpoint_path.open("a", encoding="utf-8", newline="\n") as cf:
                        cf.write(
                            json.dumps(
                                {
                                    "cache_key": ckey,
                                    "qid": rec["qid"],
                                    "reader_model": str(reader_model),
                                    "judge_model": str(judge_m),
                                    "prompt_version": _PROMPT_VERSION,
                                    "token_budget": int(token_budget),
                                    "category": rec["category"],
                                    "predicted_answer": rec["predicted_answer"],
                                    "token_f1": rec["token_f1"],
                                    "exact_match": rec["exact_match"],
                                    "judge_correct": rec["judge_correct"],
                                }
                            )
                            + "\n"
                        )
            return rec

        completed = 0
        correct_so_far = 0
        total_eval = len(all_records)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(_eval_one, rec) for rec in all_records]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    done = fut.result()
                    completed += 1
                    if done.get("judge_correct"):
                        correct_so_far += 1
                    if completed % 50 == 0 or completed == total_eval:
                        print(
                            f"  LoCoMo LLM eval: {completed}/{total_eval} "
                            f"({100.0 * correct_so_far / completed:.1f}% judge acc so far)",
                            flush=True,
                        )
            except Exception:
                for pending_fut in futs:
                    pending_fut.cancel()
                raise

    # Aggregate by category and overall
    by_cat: Dict[str, Dict[str, Any]] = {}
    for cat_num, cat_name in CATEGORY_NAMES.items():
        rows = [r for r in all_records if r["category"] == cat_num]
        if not rows:
            continue
        entry: Dict[str, Any] = {
            "count": len(rows),
            "evidence_recall_pct": round(100.0 * sum(r["evidence_recall"] for r in rows) / len(rows), 2),
            "evidence_any_hit_pct": round(100.0 * sum(r["evidence_any_hit"] for r in rows) / len(rows), 2),
            "avg_context_tokens": round(sum(r["context_tokens"] for r in rows) / len(rows), 1),
        }
        if llm_enabled:
            entry["token_f1_pct"] = round(100.0 * sum(r["token_f1"] for r in rows) / len(rows), 2)
            entry["exact_match_pct"] = round(100.0 * sum(r["exact_match"] for r in rows) / len(rows), 2)
            entry["llm_judge_accuracy_pct"] = round(
                100.0 * sum(1 for r in rows if r["judge_correct"]) / len(rows), 2
            )
        by_cat[f"cat{cat_num}_{cat_name}"] = entry

    n = max(1, len(all_records))
    overall: Dict[str, Any] = {
        "questions_evaluated": len(all_records),
        "conversations_evaluated": len(convs),
        "token_budget": token_budget,
        "max_context_tokens_observed": max(token_counts) if token_counts else 0,
        "avg_context_tokens": round(sum(token_counts) / n, 1),
        "evidence_recall_pct": round(100.0 * sum(r["evidence_recall"] for r in all_records) / n, 2),
        "evidence_any_hit_pct": round(100.0 * sum(r["evidence_any_hit"] for r in all_records) / n, 2),
        "retrieval_latency": latency_summary(retrieval_latencies),
    }
    if llm_enabled:
        overall["reader_model"] = reader_model
        overall["judge_model"] = judge_m
        overall["exact_match_mode"] = "strict_normalized"
        overall["token_f1_pct"] = round(100.0 * sum(r["token_f1"] for r in all_records) / n, 2)
        overall["exact_match_pct"] = round(100.0 * sum(r["exact_match"] for r in all_records) / n, 2)
        overall["llm_judge_accuracy_pct"] = round(
            100.0 * sum(1 for r in all_records if r["judge_correct"]) / n, 2
        )

    return {
        "benchmark": "locomo_cat1_to_4",
        "dataset": {
            "source": LOCOMO_URL,
            "sha256": dataset_sha,
            "categories_included": list(CATEGORY_NAMES.keys()),
        },
        "env": env_metadata(embed_backend=embed_backend, vector_backend=vector_backend),
        "published_baselines": PUBLISHED_BASELINES,
        "overall": overall,
        "by_category": by_cat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Neural Vault LoCoMo (Cat 1-4) benchmark")
    parser.add_argument("--embed-mode", default="onnx", choices=["onnx", "onnx-strict", "hash"])
    parser.add_argument("--token-budget", type=int, default=1024)
    parser.add_argument("--max-conversations", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--llm-base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:4000/v1"))
    parser.add_argument("--llm-api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--reader-model", default="")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    result = run_benchmark(
        embed_mode=args.embed_mode,
        token_budget=args.token_budget,
        max_conversations=args.max_conversations,
        max_questions=args.max_questions,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        reader_model=args.reader_model,
        judge_model=args.judge_model,
        concurrency=args.concurrency,
        retrieval_only=args.retrieval_only or not (args.reader_model and args.judge_model),
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps({"overall": result["overall"], "by_category": result["by_category"]}, indent=2))


if __name__ == "__main__":
    main()
