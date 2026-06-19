from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError("Please install sentence-transformers: pip install sentence-transformers") from exc

from ..base_memory import BaseMemoryProvider
from ..memory_types import (
    MemoryItem,
    MemoryItemType,
    MemoryRequest,
    MemoryResponse,
    MemoryStatus,
    MemoryType,
    TrajectoryData,
)


def load_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir: str = "./storage/models",
) -> SentenceTransformer:
    os.makedirs(cache_dir, exist_ok=True)
    local_model_path = os.path.join(cache_dir, model_name.replace("/", "_"))

    try:
        if os.path.exists(local_model_path) and os.listdir(local_model_path):
            return SentenceTransformer(local_model_path)
    except Exception as exc:
        print(f"[ContrastiveMemory] Local embedding load failed: {exc}", file=sys.stderr)

    model = SentenceTransformer(model_name)
    model.save(local_model_path)
    return model


class ContrastiveMemoryEvolutionProvider(BaseMemoryProvider):
    """
    Contrastive memory evolution.

    Successful trajectories create candidate memories. Failed trajectories are
    stored as negative boundary cases; they do not directly provide knowledge
    during retrieval. Before a successful candidate enters long-term memory, it
    is checked against the failure bank. If the same rule also covers failures,
    the memory is narrowed with applicability and caution conditions.
    """

    TAG_RULES = {
        "time_boundary": r"截至|截止|期间|从.+到|至|成立|年|月|202[0-9]|201[0-9]|1949|2009|2015",
        "counting_or_calculation": r"多少|几|计算|平均|差|距离|百分|数量|总共|共计|排名|第[一二三四五六七八九十]|最高|最低|胜|负|FLOP|GFLOP",
        "entity_disambiguation": r"哪个|哪两个|谁|什么|教授|演员|up主|作者|论文|发表|姓氏|车型|干员|金属|奖牌|校长|成员|角色|导师|观察员|选手|歌手|球员",
        "multimedia_or_web_specific": r"视频|封面|B站|up主|演员|出场|字幕|图片|音频|专访|作品|综艺|节目|乐队|小队|电影|电视剧|歌曲|MV|台词|剧场|专辑",
        "structured_data": r"表|排名|站间距|统计|列表|历任|论文|车型|奖牌榜|QS|名单|top5|Top5|TOP5|成员|各季",
        "sequence_or_order": r"最后一位|最后一个|第一轮|出场|顺序|进球|第几集|第几首|最后一张|第二小节",
        "tool_needed": r"计算|距离|坐标|站间距|熔点|GPU|FLOP|百分|平均|外心|公里|米",
    }

    def __init__(self, config: Optional[dict] = None):
        super().__init__(MemoryType.CONTRASTIVE_MEMORY_EVOLUTION, config or {})
        cfg = self.config
        self.model = cfg.get("model")
        self.storage_dir = cfg.get("storage_dir", "./storage/contrastive_memory_evolution")
        self.records_path = os.path.join(self.storage_dir, cfg.get("records_file", "contrastive_memories.json"))
        self.embedding_model_name = cfg.get("embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.embedding_cache_dir = cfg.get("embedding_cache_dir", "./storage/models")
        self.top_k = int(cfg.get("top_k", 2))
        self.merge_threshold = float(cfg.get("merge_threshold", 0.78))
        self.contrast_threshold = float(cfg.get("contrast_threshold", 0.42))
        self.max_negative_boundaries = int(cfg.get("max_negative_boundaries", 3))
        self.max_failure_cases = int(cfg.get("max_failure_cases", 120))

        self.embedding_model: Optional[SentenceTransformer] = None
        self.memories: List[Dict[str, Any]] = []
        self.memory_embs: np.ndarray = np.empty((0, 384), dtype=np.float32)
        self.failure_cases: List[Dict[str, Any]] = []
        self.failure_embs: np.ndarray = np.empty((0, 384), dtype=np.float32)
        self._last_provided: Dict[str, List[str]] = {}

    def initialize(self) -> bool:
        os.makedirs(self.storage_dir, exist_ok=True)
        self.embedding_model = load_embedding_model(self.embedding_model_name, self.embedding_cache_dir)
        self._load_store()
        return True

    def provide_memory(self, request: MemoryRequest) -> MemoryResponse:
        if request.status != MemoryStatus.BEGIN:
            return MemoryResponse([], self.memory_type, 0, request_id=str(uuid.uuid4()))

        query = (request.query or "").strip()
        if not query or not self.memories:
            return MemoryResponse([], self.memory_type, 0, request_id=str(uuid.uuid4()))

        qvec = self._embed_texts([query])
        if qvec.size == 0:
            return MemoryResponse([], self.memory_type, 0, request_id=str(uuid.uuid4()))

        idxs, scores = self._rank_memories(query, qvec, self.top_k)
        selected = []
        for idx, score in zip(idxs, scores):
            if idx >= len(self.memories):
                continue
            rec = dict(self.memories[idx])
            rec["_score"] = float(score)
            selected.append(rec)

        if selected:
            self._last_provided[self._query_key(query)] = [rec.get("id", "") for rec in selected if rec.get("id")]

        items = [
            MemoryItem(
                id=rec.get("id", str(uuid.uuid4())),
                content=self._format_memory(rec),
                metadata={
                    "kind": "contrastive_memory",
                    "similarity_score": rec.get("_score", 0.0),
                    "quality_score": rec.get("quality_score", 0.0),
                    "negative_boundary_count": len(rec.get("negative_boundaries", [])),
                },
                score=rec.get("_score", 0.0),
                type=MemoryItemType.TEXT,
            )
            for rec in selected
        ]

        return MemoryResponse(items, self.memory_type, len(items), request_id=str(uuid.uuid4()))

    def take_in_memory(self, trajectory_data: TrajectoryData) -> Tuple[bool, str]:
        meta = trajectory_data.metadata or {}
        is_success = meta.get("is_correct") is True
        query = (trajectory_data.query or "").strip()
        if not query:
            return False, "empty query"

        self._update_usage_scores(query, is_success)

        if not is_success:
            failure = self._build_failure_case(trajectory_data)
            self._add_failure_case(failure)
            changed = self._refresh_memory_boundaries(failure)
            self._save_store()
            return True, f"stored failure boundary; refreshed {changed} memories"

        candidate = self._candidate_from_success(trajectory_data)
        candidate = self._contrast_candidate(candidate)
        merged = self._merge_or_add(candidate)
        self._save_store()
        return True, merged

    def _candidate_from_success(self, trajectory_data: TrajectoryData) -> Dict[str, Any]:
        query = trajectory_data.query or ""
        features = self._extract_features(query)
        trajectory_text = self._trajectory_to_text(trajectory_data)
        meta = trajectory_data.metadata or {}

        llm_candidate = self._candidate_with_llm(query, trajectory_data.result, trajectory_text, features)
        if not llm_candidate:
            llm_candidate = self._heuristic_candidate(query, features)

        rid = str(uuid.uuid4())
        candidate = {
            "id": rid,
            "strategy": self._compact(self._stringify(llm_candidate.get("strategy", "")), 500),
            "applies_when": self._as_list(llm_candidate.get("applies_when"))[:5],
            "use_with_caution": self._as_list(llm_candidate.get("use_with_caution"))[:5],
            "avoid_when": self._as_list(llm_candidate.get("avoid_when"))[:5],
            "task_family": llm_candidate.get("task_family") or features.get("question_form", "general"),
            "tags": features.get("tags", []),
            "source_successes": [{
                "query": query,
                "result": self._compact(trajectory_data.result, 500),
                "metadata": meta,
                "ts": int(time.time()),
            }],
            "negative_boundaries": [],
            "usage_count": 0,
            "success_count": 0,
            "quality_score": 1.0,
            "ts": int(time.time()),
        }
        if not candidate["applies_when"]:
            candidate["applies_when"] = self._default_applicability(features)
        if not candidate["use_with_caution"]:
            candidate["use_with_caution"] = self._default_cautions(features)
        return candidate

    def _candidate_with_llm(
        self,
        query: str,
        result: Any,
        trajectory_text: str,
        features: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if self.model is None:
            return None

        prompt = f"""
You are evolving long-term procedural memory for a web-search agent.
Use ONLY this successful trajectory to propose one reusable memory.

The memory must have three parts:
1. strategy: what to do.
2. applies_when: narrow conditions where the strategy is likely valid.
3. use_with_caution: states where the strategy may fail and needs extra checks.

Return strict JSON with keys:
task_family, strategy, applies_when, use_with_caution, avoid_when.
Each condition list should contain short strings.

[Task]
{query}

[Task features]
{json.dumps(features, ensure_ascii=False)}

[Final result]
{result}

[Successful trajectory]
{trajectory_text[:5000]}
""".strip()
        try:
            resp = self.model([{"role": "user", "content": [{"type": "text", "text": prompt}]}])
            raw = getattr(resp, "content", str(resp))
            return self._parse_json_object(raw)
        except Exception as exc:
            print(f"[ContrastiveMemory] candidate LLM failed: {exc}", file=sys.stderr)
            return None

    def _heuristic_candidate(self, query: str, features: Dict[str, Any]) -> Dict[str, Any]:
        tags = set(features.get("tags", []))
        strategy_bits = []
        if "time_boundary" in tags:
            strategy_bits.append("first pin down the exact time window and exclude entities outside it")
        if "structured_data" in tags:
            strategy_bits.append("prefer authoritative structured lists/tables and reconcile duplicates before counting")
        if "entity_disambiguation" in tags:
            strategy_bits.append("verify entity identity, title wording, and aliases before using a source")
        if "counting_or_calculation" in tags:
            strategy_bits.append("write the candidate set explicitly, then count or calculate from that set")
        if "multimedia_or_web_specific" in tags:
            strategy_bits.append("verify the exact episode/work/source and inspect the relevant order or timestamp")
        if not strategy_bits:
            strategy_bits.append("search for authoritative sources, cross-check evidence, and answer only after resolving conflicts")

        return {
            "task_family": features.get("question_form", "general"),
            "strategy": "; ".join(strategy_bits) + ".",
            "applies_when": self._default_applicability(features),
            "use_with_caution": self._default_cautions(features),
            "avoid_when": [],
        }

    def _contrast_candidate(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        negative_hits = self._matching_failures(candidate)
        candidate["negative_boundaries"] = negative_hits[: self.max_negative_boundaries]
        if negative_hits:
            candidate["use_with_caution"] = self._dedupe_list(
                candidate.get("use_with_caution", [])
                + [self._boundary_to_caution(hit) for hit in negative_hits[: self.max_negative_boundaries]]
            )[:6]
            candidate["applies_when"] = self._dedupe_list(
                candidate.get("applies_when", [])
                + ["the source scope, entity title, and scoring format have been explicitly checked against the question wording"]
            )[:6]

        penalty = min(0.55, 0.16 * len(negative_hits))
        candidate["quality_score"] = round(max(0.2, 1.0 - penalty), 3)
        return candidate

    def _merge_or_add(self, candidate: Dict[str, Any]) -> str:
        text = self._memory_search_text(candidate)
        cvec = self._embed_texts([text])
        if cvec.size == 0 or not self.memories or self.memory_embs.size == 0:
            self._append_memory(candidate, cvec[0] if cvec.size else None)
            return f"created contrastive memory {candidate['id']}"

        idxs, scores = self._search(cvec, self.memory_embs, 1)
        if idxs and scores and scores[0] >= self.merge_threshold:
            idx = idxs[0]
            rec = self.memories[idx]
            rec["strategy"] = self._merge_text(rec.get("strategy", ""), candidate.get("strategy", ""))
            rec["applies_when"] = self._dedupe_list(rec.get("applies_when", []) + candidate.get("applies_when", []))[:6]
            rec["use_with_caution"] = self._dedupe_list(rec.get("use_with_caution", []) + candidate.get("use_with_caution", []))[:6]
            rec["avoid_when"] = self._dedupe_list(rec.get("avoid_when", []) + candidate.get("avoid_when", []))[:6]
            rec["tags"] = self._dedupe_list(rec.get("tags", []) + candidate.get("tags", []))
            rec.setdefault("source_successes", []).extend(candidate.get("source_successes", []))
            rec["source_successes"] = rec["source_successes"][-12:]
            rec["negative_boundaries"] = self._dedupe_boundaries(
                rec.get("negative_boundaries", []) + candidate.get("negative_boundaries", [])
            )[: self.max_negative_boundaries]
            rec["quality_score"] = round((float(rec.get("quality_score", 1.0)) + float(candidate.get("quality_score", 1.0))) / 2, 3)
            rec["ts"] = int(time.time())
            self.memories[idx] = rec
            new_vec = self._embed_texts([self._memory_search_text(rec)])
            if new_vec.size:
                self.memory_embs[idx] = new_vec[0]
            return f"merged into contrastive memory {rec.get('id')}"

        self._append_memory(candidate, cvec[0] if cvec.size else None)
        return f"created contrastive memory {candidate['id']}"

    def _append_memory(self, rec: Dict[str, Any], emb: Optional[np.ndarray]) -> None:
        self.memories.append(rec)
        if emb is None:
            emb = np.zeros((384,), dtype=np.float32)
        if self.memory_embs is None or self.memory_embs.size == 0:
            self.memory_embs = emb.reshape(1, -1)
        else:
            self.memory_embs = np.vstack([self.memory_embs, emb])

    def _build_failure_case(self, trajectory_data: TrajectoryData) -> Dict[str, Any]:
        meta = trajectory_data.metadata or {}
        return {
            "id": str(uuid.uuid4()),
            "query": trajectory_data.query,
            "tags": self._extract_features(trajectory_data.query).get("tags", []),
            "question_form": self._extract_features(trajectory_data.query).get("question_form", "general"),
            "result": self._compact(trajectory_data.result, 600),
            "extracted_answer": self._compact(meta.get("extracted_answer", ""), 160),
            "golden_answer": self._compact(meta.get("golden_answer", ""), 160),
            "grader_explanation": self._compact(meta.get("grader_explanation", ""), 260),
            "metadata": meta,
            "ts": int(time.time()),
        }

    def _add_failure_case(self, failure: Dict[str, Any]) -> None:
        self.failure_cases.append(failure)
        fvec = self._embed_texts([self._failure_search_text(failure)])
        emb = fvec[0] if fvec.size else np.zeros((384,), dtype=np.float32)
        if self.failure_embs is None or self.failure_embs.size == 0:
            self.failure_embs = emb.reshape(1, -1)
        else:
            self.failure_embs = np.vstack([self.failure_embs, emb])

        if len(self.failure_cases) > self.max_failure_cases:
            overflow = len(self.failure_cases) - self.max_failure_cases
            self.failure_cases = self.failure_cases[overflow:]
            self.failure_embs = self.failure_embs[overflow:]

    def _refresh_memory_boundaries(self, failure: Dict[str, Any]) -> int:
        changed = 0
        for rec in self.memories:
            overlap = self._case_overlap_score(rec, failure)
            if overlap < self.contrast_threshold:
                continue
            boundary = self._failure_to_boundary(failure, overlap)
            rec["negative_boundaries"] = self._dedupe_boundaries(rec.get("negative_boundaries", []) + [boundary])[
                : self.max_negative_boundaries
            ]
            rec["use_with_caution"] = self._dedupe_list(
                rec.get("use_with_caution", []) + [self._boundary_to_caution(boundary)]
            )[:6]
            rec["quality_score"] = round(max(0.2, float(rec.get("quality_score", 1.0)) - 0.12), 3)
            changed += 1
        return changed

    def _matching_failures(self, candidate: Dict[str, Any]) -> List[Dict[str, Any]]:
        scored = []
        for failure in self.failure_cases:
            score = self._case_overlap_score(candidate, failure)
            if score >= self.contrast_threshold:
                scored.append(self._failure_to_boundary(failure, score))
        scored.sort(key=lambda item: item.get("overlap_score", 0.0), reverse=True)
        return scored

    def _case_overlap_score(self, memory: Dict[str, Any], failure: Dict[str, Any]) -> float:
        mem_tags = set(memory.get("tags", []))
        fail_tags = set(failure.get("tags", []))
        tag_score = len(mem_tags & fail_tags) / max(1, len(mem_tags | fail_tags))

        mem_text = self._memory_search_text(memory)
        fail_text = self._failure_search_text(failure)
        lex_score = self._lexical_overlap(mem_text, fail_text)

        emb_score = 0.0
        try:
            vecs = self._embed_texts([mem_text, fail_text])
            if vecs.shape[0] == 2:
                emb_score = float(cosine_similarity(vecs[0].reshape(1, -1), vecs[1].reshape(1, -1))[0][0])
        except Exception:
            emb_score = 0.0

        return round(0.42 * tag_score + 0.28 * lex_score + 0.30 * max(0.0, emb_score), 4)

    def _format_memory(self, rec: Dict[str, Any]) -> str:
        parts = [
            "[Contrastive Memory Evolution]",
            "This memory was generated from successful trajectories and narrowed by failed cases used only as negative boundaries.",
            f"Task family: {rec.get('task_family', 'general')}; quality={float(rec.get('quality_score', 0.0)):.2f}.",
            "",
            "Do:",
            f"- {self._stringify(rec.get('strategy', '')).strip()}",
        ]

        if rec.get("applies_when"):
            parts.append("")
            parts.append("Use when:")
            parts.extend(f"- {item}" for item in rec.get("applies_when", [])[:5])

        if rec.get("use_with_caution"):
            parts.append("")
            parts.append("Use with caution:")
            parts.extend(f"- {self._public_caution(item)}" for item in rec.get("use_with_caution", [])[:5])

        if rec.get("avoid_when"):
            parts.append("")
            parts.append("Avoid when:")
            parts.extend(f"- {item}" for item in rec.get("avoid_when", [])[:4])

        boundaries = rec.get("negative_boundaries", [])[: self.max_negative_boundaries]
        if boundaries:
            parts.append("")
            parts.append("Negative boundary checks:")
            for boundary in boundaries:
                wrong = boundary.get("wrong_answer") or boundary.get("result")
                note = boundary.get("failure_note") or boundary.get("query", "")
                line = f"- Similar failures existed; re-check before applying. {note}"
                if wrong:
                    line += f" Wrong pattern: {wrong}."
                parts.append(self._compact(line, 360))

        return "\n".join(parts).strip()

    def _update_usage_scores(self, query: str, is_success: bool) -> None:
        ids = self._last_provided.pop(self._query_key(query), [])
        if not ids:
            return
        id_set = set(ids)
        for rec in self.memories:
            if rec.get("id") not in id_set:
                continue
            rec["usage_count"] = int(rec.get("usage_count", 0)) + 1
            if is_success:
                rec["success_count"] = int(rec.get("success_count", 0)) + 1
            attempts = max(1, int(rec.get("usage_count", 0)))
            rate = int(rec.get("success_count", 0)) / attempts
            rec["quality_score"] = round(0.45 + 0.55 * rate, 3)

    def _search(self, qvec: np.ndarray, embs: np.ndarray, top_k: int) -> Tuple[List[int], List[float]]:
        if embs is None or embs.size == 0:
            return [], []
        if len(qvec.shape) == 1:
            qvec = qvec.reshape(1, -1)
        sims = cosine_similarity(qvec, embs)[0]
        k = min(top_k, len(sims))
        idxs = np.argsort(-sims)[:k].tolist()
        return idxs, [float(sims[i]) for i in idxs]

    def _rank_memories(self, query: str, qvec: np.ndarray, top_k: int) -> Tuple[List[int], List[float]]:
        if self.memory_embs is None or self.memory_embs.size == 0:
            return [], []
        if len(qvec.shape) == 1:
            qvec = qvec.reshape(1, -1)
        embed_sims = cosine_similarity(qvec, self.memory_embs)[0]
        query_features = self._extract_features(query)
        query_tags = set(query_features.get("tags", []))

        scored = []
        for idx, rec in enumerate(self.memories):
            rec_tags = set(rec.get("tags", []))
            tag_score = len(query_tags & rec_tags) / max(1, len(query_tags | rec_tags))
            lex_score = self._lexical_overlap(query, self._memory_search_text(rec))
            combined = 0.55 * float(embed_sims[idx]) + 0.33 * tag_score + 0.12 * lex_score
            combined -= self._domain_mismatch_penalty(query, rec)
            scored.append((idx, round(combined, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        selected = scored[: min(top_k, len(scored))]
        return [idx for idx, _ in selected], [score for _, score in selected]

    def _domain_mismatch_penalty(self, query: str, rec: Dict[str, Any]) -> float:
        text = self._memory_search_text(rec).lower()
        q = query.lower()
        penalty = 0.0
        domain_rules = [
            (r"k-pop|韩团|绿卡|回归曲|油管|youtube|mv", r"韩团|k-pop|绿卡|回归曲|油管|youtube|mv", 0.34),
            (r"bilibili|b站|每周必看|up主", r"b站|bilibili|每周必看|up主", 0.30),
            (r"影视飓风|哈苏|技术 term|technical term|戏称", r"影视飓风|哈苏|戏称|技术|视频", 0.30),
            (r"classical chinese|古文|曰|direct speech", r"古文|曰|文言|小说|说了几句", 0.28),
            (r"financial|gold|contract|au\\(t\\+d\\)|黄金", r"金融|黄金|合约|au\\(t\\+d\\)|价格", 0.30),
        ]
        for memory_pattern, query_pattern, value in domain_rules:
            if re.search(memory_pattern, text) and not re.search(query_pattern, q):
                penalty += value
        return min(0.6, penalty)

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts or self.embedding_model is None:
            return np.array([], dtype=np.float32)
        try:
            return self.embedding_model.encode(texts, convert_to_numpy=True).astype(np.float32)
        except Exception as exc:
            print(f"[ContrastiveMemory] embedding failed: {exc}", file=sys.stderr)
            return np.array([], dtype=np.float32)

    def _extract_features(self, query: str) -> Dict[str, Any]:
        text = query or ""
        tags = [tag for tag, pattern in self.TAG_RULES.items() if re.search(pattern, text, flags=re.IGNORECASE)]
        if re.search(r"多少|几|数量|共计|平均|百分|差", text):
            form = "count_or_compute"
        elif re.search(r"哪|谁|什么|哪个", text):
            form = "identify_entity"
        elif re.search(r"是否|对不对|正确", text):
            form = "verify"
        else:
            form = "general"
        return {"tags": tags, "question_form": form, "length": len(text)}

    def _trajectory_to_text(self, trajectory_data: TrajectoryData) -> str:
        parts = [f"Task: {trajectory_data.query}"]
        for i, step in enumerate(trajectory_data.trajectory or [], 1):
            if isinstance(step, dict):
                name = step.get("name") or step.get("type") or f"step_{i}"
                value = step.get("value") or step.get("content") or step.get("obs") or ""
                think = step.get("think") or step.get("cot_think") or ""
                parts.append(f"Step {i} {name}: {self._compact(value, 900)} {self._compact(think, 360)}")
            else:
                parts.append(f"Step {i}: {self._compact(step, 900)}")
        if trajectory_data.result:
            parts.append(f"Final Result: {self._compact(trajectory_data.result, 900)}")
        return "\n".join(parts)

    def _parse_json_object(self, raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        text = str(raw).strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            text = match.group(0)
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _default_applicability(self, features: Dict[str, Any]) -> List[str]:
        tags = set(features.get("tags", []))
        conditions = []
        if "time_boundary" in tags:
            conditions.append("the start/end date or event boundary is explicit and all candidates can be filtered by it")
        if "structured_data" in tags:
            conditions.append("there is an authoritative list, table, or page that defines the candidate set")
        if "entity_disambiguation" in tags:
            conditions.append("the target entity and title/role wording have been disambiguated")
        if "counting_or_calculation" in tags:
            conditions.append("the candidate set is enumerated before doing the count or calculation")
        return conditions or ["the current task matches the successful task pattern in goal and evidence type"]

    def _default_cautions(self, features: Dict[str, Any]) -> List[str]:
        tags = set(features.get("tags", []))
        cautions = ["do not reuse the strategy if the source definition or output format differs from the current question"]
        if "entity_disambiguation" in tags:
            cautions.append("aliases, acting/interim roles, and same-name entities may change the answer")
        if "time_boundary" in tags:
            cautions.append("entities whose interval only partially overlaps the time window must be handled explicitly")
        if "counting_or_calculation" in tags:
            cautions.append("check whether ties, duplicates, or category exclusions are accepted by the grader")
        return cautions

    def _failure_to_boundary(self, failure: Dict[str, Any], overlap: float) -> Dict[str, Any]:
        return {
            "failure_id": failure.get("id"),
            "query": self._compact(failure.get("query", ""), 180),
            "wrong_answer": self._compact(failure.get("extracted_answer") or failure.get("result", ""), 120),
            "failure_note": self._failure_note(failure),
            "overlap_score": round(float(overlap), 4),
        }

    def _failure_note(self, failure: Dict[str, Any]) -> str:
        tags = ", ".join(failure.get("tags", [])) or "general"
        wrong = failure.get("extracted_answer") or failure.get("result")
        if wrong:
            return self._compact(
                f"Matched a failed {tags} task where the final answer pattern was rejected; use the failure only as a boundary, not as a source of facts.",
                180,
            )
        return self._compact(
            f"Matched a failed {tags} task; verify whether this memory is too broad for the current source scope.",
            180,
        )

    def _boundary_to_caution(self, boundary: Dict[str, Any]) -> str:
        wrong = boundary.get("wrong_answer")
        if wrong:
            return f"a similar task failed after producing {wrong}; do not reuse this memory until source scope, entity definition, and final answer format are independently verified"
        if boundary.get("failure_note"):
            return f"a similar task failed under this boundary: {boundary.get('failure_note')}"
        return "a similar failed case matched this memory, so add an explicit source-scope and answer-format check"

    def _memory_search_text(self, rec: Dict[str, Any]) -> str:
        source_queries = " ".join(str(item.get("query", "")) for item in rec.get("source_successes", []))
        boundary_queries = " ".join(str(item.get("query", "")) for item in rec.get("negative_boundaries", []))
        return " ".join([
            str(rec.get("task_family", "")),
            str(rec.get("strategy", "")),
            " ".join(rec.get("applies_when", [])),
            " ".join(rec.get("use_with_caution", [])),
            " ".join(rec.get("tags", [])),
            source_queries,
            boundary_queries,
        ])

    def _failure_search_text(self, failure: Dict[str, Any]) -> str:
        return " ".join([
            str(failure.get("query", "")),
            str(failure.get("result", "")),
            str(failure.get("extracted_answer", "")),
            str(failure.get("grader_explanation", "")),
            " ".join(failure.get("tags", [])),
        ])

    def _lexical_overlap(self, a: str, b: str) -> float:
        ta = set(re.findall(r"[\w\u4e00-\u9fff]+", a.lower()))
        tb = set(re.findall(r"[\w\u4e00-\u9fff]+", b.lower()))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, len(ta | tb))

    def _merge_text(self, old: str, new: str) -> str:
        old = (old or "").strip()
        new = (new or "").strip()
        if not old:
            return new
        if not new or new in old:
            return old
        return self._compact(f"{old} Also: {new}", 650)

    def _dedupe_list(self, items: List[Any]) -> List[str]:
        seen = set()
        out = []
        for item in items:
            text = self._compact(item, 260)
            key = text.lower()
            if not text or key in seen:
                continue
            seen.add(key)
            out.append(text)
        return out

    def _dedupe_boundaries(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for item in items:
            key = item.get("failure_id") or item.get("query")
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(item)
        out.sort(key=lambda x: x.get("overlap_score", 0.0), reverse=True)
        return out

    def _as_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        text = str(value).strip()
        return [text] if text else []

    def _stringify(self, value: Any) -> str:
        if isinstance(value, list):
            return " ".join(str(v).strip() for v in value if str(v).strip())
        return str(value or "").strip()

    def _compact(self, value: Any, limit: int) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 3)] + "..."

    def _public_caution(self, value: Any) -> str:
        text = self._compact(value, 260)
        text = re.sub(
            r";?\s*verify why the expected answer is .*? before finalizing",
            "; independently verify source scope, entity definition, and answer format before finalizing",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"Expected answer:\s*[^.;。]+[.;。]?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"正确答案是[^，。,.;；]+[，。,.;；]?", "", text)
        return self._compact(text, 260)

    def _query_key(self, query: str) -> str:
        return re.sub(r"\s+", " ", query or "").strip()[:500]

    def _load_store(self) -> None:
        if not os.path.exists(self.records_path):
            return
        try:
            with open(self.records_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.memories = data.get("memories", [])
            self.failure_cases = data.get("failure_cases", [])
            self.memories = [self._sanitize_loaded_memory(rec) for rec in self.memories]
            mem_embs = data.get("memory_embeddings", [])
            fail_embs = data.get("failure_embeddings", [])
            self.memory_embs = np.array(mem_embs, dtype=np.float32) if mem_embs else np.empty((0, 384), dtype=np.float32)
            self.failure_embs = np.array(fail_embs, dtype=np.float32) if fail_embs else np.empty((0, 384), dtype=np.float32)

            if len(self.memory_embs) != len(self.memories):
                self.memory_embs = self._embed_texts([self._memory_search_text(rec) for rec in self.memories])
            if len(self.failure_embs) != len(self.failure_cases):
                self.failure_embs = self._embed_texts([self._failure_search_text(rec) for rec in self.failure_cases])
        except Exception as exc:
            print(f"[ContrastiveMemory] failed to load store: {exc}", file=sys.stderr)
            self.memories = []
            self.failure_cases = []
            self.memory_embs = np.empty((0, 384), dtype=np.float32)
            self.failure_embs = np.empty((0, 384), dtype=np.float32)

    def _save_store(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        data = {
            "memories": self.memories,
            "memory_embeddings": self.memory_embs.tolist() if self.memory_embs is not None and self.memory_embs.size else [],
            "failure_cases": self.failure_cases,
            "failure_embeddings": self.failure_embs.tolist() if self.failure_embs is not None and self.failure_embs.size else [],
        }
        with open(self.records_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _sanitize_loaded_memory(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        rec["use_with_caution"] = [self._public_caution(item) for item in rec.get("use_with_caution", [])]
        tags = set(rec.get("tags", []))
        for source in rec.get("source_successes", []):
            tags.update(self._extract_features(source.get("query", "")).get("tags", []))
        for boundary in rec.get("negative_boundaries", []):
            tags.update(self._extract_features(boundary.get("query", "")).get("tags", []))
        rec["tags"] = sorted(tags)
        clean_boundaries = []
        for boundary in rec.get("negative_boundaries", []):
            boundary.pop("expected_answer", None)
            boundary.pop("grader_explanation_private", None)
            boundary.pop("grader_explanation", None)
            if "failure_note" not in boundary:
                boundary["failure_note"] = "Matched a similar failed task; use it only as an applicability boundary, not as a source of facts."
            clean_boundaries.append(boundary)
        rec["negative_boundaries"] = clean_boundaries
        return rec
