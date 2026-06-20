from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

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


class FalsifiableMemoryEvolutionProvider(BaseMemoryProvider):
    """
    Falsifiable Memory Evolution.

    A memory is stored as a contract rather than a plain hint. Each contract
    contains a reusable strategy plus explicit applicability probes, execution
    checkpoints, and abort conditions. Retrieval first finds similar contracts,
    then gates them with probes before exposing them to the agent.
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

    TAG_PROBES = {
        "time_boundary": {
            "id": "probe_time_scope",
            "question": "Does the task state a time window or event boundary that can be checked before applying the memory?",
            "signal": r"截至|截止|期间|从.+到|至|年|月|202[0-9]|201[0-9]|1949|2009|2015",
        },
        "counting_or_calculation": {
            "id": "probe_enumerable_set",
            "question": "Can the candidate set be explicitly enumerated before counting or calculating?",
            "signal": r"多少|几|计算|平均|差|距离|百分|数量|总共|共计|排名|top|Top|TOP|成员|列表|名单|论文|奖牌",
        },
        "entity_disambiguation": {
            "id": "probe_entity_identity",
            "question": "Does the task contain a named entity, title, role, or alias that must be disambiguated?",
            "signal": r"《[^》]+》|[A-Za-z][A-Za-z0-9 .'-]{2,}|谁|哪个|哪两个|作者|演员|教授|up主|选手|歌手|球员|导师",
        },
        "multimedia_or_web_specific": {
            "id": "probe_source_modality",
            "question": "Does the answer depend on a specific web, video, audio, episode, or media source?",
            "signal": r"视频|封面|B站|bilibili|up主|字幕|图片|音频|综艺|节目|乐队|电影|电视剧|MV|专辑",
        },
        "structured_data": {
            "id": "probe_structured_source",
            "question": "Is there likely to be a list, table, ranking, paper list, or official roster defining the evidence set?",
            "signal": r"表|排名|统计|列表|历任|论文|车型|奖牌榜|QS|名单|top5|Top5|TOP5|成员|各季",
        },
        "sequence_or_order": {
            "id": "probe_ordered_evidence",
            "question": "Does the task require preserving order, chronology, episode order, or final/first occurrence?",
            "signal": r"最后|第一|第二|顺序|出场|第几|首位|末位",
        },
        "tool_needed": {
            "id": "probe_tool_check",
            "question": "Does the task need a calculation, unit conversion, coordinate computation, or other tool-checkable step?",
            "signal": r"计算|距离|坐标|站间距|熔点|GPU|FLOP|百分|平均|外心|公里|米",
        },
    }

    def __init__(self, config: Optional[dict] = None):
        super().__init__(MemoryType.FALSIFIABLE_MEMORY_EVOLUTION, config or {})
        cfg = self.config
        self.storage_dir = cfg.get("storage_dir", "./storage/falsifiable_memory_evolution")
        self.contracts_path = os.path.join(self.storage_dir, cfg.get("contracts_file", "memory_contracts.json"))
        self.top_k = int(cfg.get("top_k", 2))
        self.min_score = float(cfg.get("min_score", 0.18))
        self.min_probe_pass_rate = float(cfg.get("min_probe_pass_rate", 0.5))
        self.merge_threshold = float(cfg.get("merge_threshold", 0.62))
        self.max_falsifiers_per_contract = int(cfg.get("max_falsifiers_per_contract", 6))

        self.contracts: List[Dict[str, Any]] = []
        self._last_provided: Dict[str, List[str]] = {}

    def initialize(self) -> bool:
        os.makedirs(self.storage_dir, exist_ok=True)
        self._load_store()
        return True

    def provide_memory(self, request: MemoryRequest) -> MemoryResponse:
        if request.status != MemoryStatus.BEGIN:
            return MemoryResponse([], self.memory_type, 0, request_id=str(uuid.uuid4()))

        query = (request.query or "").strip()
        if not query or not self.contracts:
            return MemoryResponse([], self.memory_type, 0, request_id=str(uuid.uuid4()))

        ranked = self._rank_contracts(query)
        selected = []
        for contract, score in ranked:
            if score < self.min_score:
                continue
            probe_report = self._evaluate_probes(contract, query, request.context or "")
            if probe_report["pass_rate"] < self.min_probe_pass_rate:
                continue
            item = dict(contract)
            item["_score"] = score
            item["_probe_report"] = probe_report
            selected.append(item)
            if len(selected) >= self.top_k:
                break

        if selected:
            self._last_provided[self._query_key(query)] = [
                contract.get("id", "") for contract in selected if contract.get("id")
            ]

        items = [
            MemoryItem(
                id=contract.get("id", str(uuid.uuid4())),
                content=self._format_contract(contract),
                metadata={
                    "kind": "falsifiable_memory_contract",
                    "similarity_score": contract.get("_score", 0.0),
                    "probe_pass_rate": contract.get("_probe_report", {}).get("pass_rate", 0.0),
                    "falsifier_count": len(contract.get("falsifiers", [])),
                },
                score=contract.get("_score", 0.0),
                type=MemoryItemType.TEXT,
            )
            for contract in selected
        ]
        return MemoryResponse(items, self.memory_type, len(items), request_id=str(uuid.uuid4()))

    def take_in_memory(self, trajectory_data: TrajectoryData) -> Tuple[bool, str]:
        query = (trajectory_data.query or "").strip()
        if not query:
            return False, "empty query"

        meta = trajectory_data.metadata or {}
        is_success = meta.get("is_correct") is True
        used_ids = self._last_provided.pop(self._query_key(query), [])

        if used_ids:
            self._update_usage(used_ids, is_success)

        if is_success:
            contract = self._contract_from_success(trajectory_data)
            msg = self._merge_or_add(contract)
            self._save_store()
            return True, msg

        changed = self._absorb_falsifier(trajectory_data, used_ids)
        self._save_store()
        return True, f"absorbed falsifier; refined {changed} contracts"

    def _contract_from_success(self, trajectory_data: TrajectoryData) -> Dict[str, Any]:
        query = trajectory_data.query or ""
        features = self._extract_features(query)
        tags = features["tags"]
        return {
            "id": str(uuid.uuid4()),
            "task_family": features["question_form"],
            "tags": tags,
            "strategy": self._strategy_from_tags(tags),
            "preconditions": self._preconditions_from_tags(tags),
            "probes": self._probes_from_tags(tags),
            "checkpoints": self._checkpoints_from_tags(tags),
            "abort_conditions": self._abort_conditions_from_tags(tags),
            "source_successes": [
                {
                    "query": query,
                    "result_summary": self._compact(trajectory_data.result, 360),
                    "task_id": (trajectory_data.metadata or {}).get("task_id"),
                    "ts": int(time.time()),
                }
            ],
            "falsifiers": [],
            "usage_count": 0,
            "success_count": 0,
            "quality_score": 1.0,
            "created_at": int(time.time()),
            "updated_at": int(time.time()),
        }

    def _merge_or_add(self, candidate: Dict[str, Any]) -> str:
        if not self.contracts:
            self.contracts.append(candidate)
            return f"created falsifiable contract {candidate['id']}"

        scored = [(idx, self._contract_similarity(candidate, rec)) for idx, rec in enumerate(self.contracts)]
        idx, score = max(scored, key=lambda item: item[1])
        if score < self.merge_threshold:
            self.contracts.append(candidate)
            return f"created falsifiable contract {candidate['id']}"

        rec = self.contracts[idx]
        rec["strategy"] = self._merge_text(rec.get("strategy", ""), candidate.get("strategy", ""))
        for key in ("preconditions", "checkpoints", "abort_conditions"):
            rec[key] = self._dedupe_list(rec.get(key, []) + candidate.get(key, []))[:8]
        rec["probes"] = self._dedupe_probes(rec.get("probes", []) + candidate.get("probes", []))[:8]
        rec["tags"] = self._dedupe_list(rec.get("tags", []) + candidate.get("tags", []))
        rec.setdefault("source_successes", []).extend(candidate.get("source_successes", []))
        rec["source_successes"] = rec["source_successes"][-12:]
        rec["quality_score"] = round((float(rec.get("quality_score", 1.0)) + 1.0) / 2, 3)
        rec["updated_at"] = int(time.time())
        self.contracts[idx] = rec
        return f"merged into falsifiable contract {rec.get('id')}"

    def _absorb_falsifier(self, trajectory_data: TrajectoryData, used_ids: List[str]) -> int:
        failure = self._failure_record(trajectory_data)
        changed = 0
        target_ids = set(used_ids)

        for rec in self.contracts:
            overlap = self._case_overlap(rec, failure)
            was_used = rec.get("id") in target_ids
            if not was_used and overlap < 0.46:
                continue

            rec.setdefault("falsifiers", []).append(failure)
            rec["falsifiers"] = rec["falsifiers"][-self.max_falsifiers_per_contract :]
            rec["abort_conditions"] = self._dedupe_list(
                rec.get("abort_conditions", []) + self._abort_conditions_from_failure(failure, was_used)
            )[:10]
            rec["preconditions"] = self._dedupe_list(
                rec.get("preconditions", []) + ["Before using this contract, verify source scope, entity definition, and answer format against the exact question wording."]
            )[:10]
            rec["probes"] = self._dedupe_probes(rec.get("probes", []) + self._repair_probes_from_failure(failure))[:10]
            rec["quality_score"] = round(max(0.2, float(rec.get("quality_score", 1.0)) - (0.16 if was_used else 0.08)), 3)
            rec["updated_at"] = int(time.time())
            changed += 1
        return changed

    def _rank_contracts(self, query: str) -> List[Tuple[Dict[str, Any], float]]:
        q_features = self._extract_features(query)
        q_tags = set(q_features["tags"])
        ranked = []
        for rec in self.contracts:
            rec_tags = set(rec.get("tags", []))
            tag_score = len(q_tags & rec_tags) / max(1, len(q_tags | rec_tags))
            lex_score = self._lexical_overlap(query, self._contract_search_text(rec))
            family_score = 1.0 if q_features["question_form"] == rec.get("task_family") else 0.0
            quality = float(rec.get("quality_score", 1.0))
            score = (0.42 * tag_score + 0.36 * lex_score + 0.12 * family_score + 0.10 * quality)
            ranked.append((rec, round(score, 4)))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def _evaluate_probes(self, contract: Dict[str, Any], query: str, context: str) -> Dict[str, Any]:
        text = f"{query}\n{context}"
        probes = contract.get("probes", []) or []
        if not probes:
            return {"pass_rate": 1.0, "passed": [], "failed": []}

        passed = []
        failed = []
        for probe in probes:
            signal = probe.get("signal") or ""
            ok = bool(signal and re.search(signal, text, flags=re.IGNORECASE))
            item = {
                "id": probe.get("id", "probe"),
                "question": probe.get("question", ""),
            }
            if ok:
                passed.append(item)
            else:
                failed.append(item)
        pass_rate = len(passed) / max(1, len(probes))
        return {"pass_rate": round(pass_rate, 3), "passed": passed, "failed": failed}

    def _format_contract(self, contract: Dict[str, Any]) -> str:
        report = contract.get("_probe_report", {})
        parts = [
            "[Falsifiable Memory Contract]",
            "Use this memory only if its probes and preconditions fit the current task.",
            f"Task family: {contract.get('task_family', 'general')}; quality={float(contract.get('quality_score', 0.0)):.2f}; probe_pass_rate={float(report.get('pass_rate', 1.0)):.2f}.",
            "",
            "Strategy:",
            f"- {contract.get('strategy', '').strip()}",
        ]
        parts.extend(self._section("Preconditions", contract.get("preconditions", [])[:6]))
        parts.extend(self._section("Probes passed", [p.get("question", "") for p in report.get("passed", [])[:5]]))
        parts.extend(self._section("Execution checkpoints", contract.get("checkpoints", [])[:6]))
        parts.extend(self._section("Abort or downgrade when", contract.get("abort_conditions", [])[:6]))
        if contract.get("falsifiers"):
            parts.extend(
                self._section(
                    "Known falsifiers",
                    [self._falsifier_public_note(item) for item in contract.get("falsifiers", [])[-3:]],
                )
            )
        return "\n".join(parts).strip()

    def _strategy_from_tags(self, tags: List[str]) -> str:
        tag_set = set(tags)
        steps = []
        if "entity_disambiguation" in tag_set:
            steps.append("disambiguate the target entity, aliases, titles, and role wording before trusting a source")
        if "time_boundary" in tag_set:
            steps.append("pin down the exact time or event boundary and filter candidates by it")
        if "structured_data" in tag_set:
            steps.append("prefer authoritative lists, tables, rosters, or paper pages to define the candidate set")
        if "multimedia_or_web_specific" in tag_set:
            steps.append("verify the exact media item, episode, timestamp, subtitle, or source page")
        if "counting_or_calculation" in tag_set:
            steps.append("write the candidate set explicitly, then count or calculate from that set")
        if "sequence_or_order" in tag_set:
            steps.append("preserve the requested order instead of using a search-result order")
        if "tool_needed" in tag_set:
            steps.append("use a calculation/tool check after collecting evidence")
        if not steps:
            steps.append("cross-check authoritative evidence and answer only after resolving source conflicts")
        return "; ".join(steps) + "."

    def _preconditions_from_tags(self, tags: List[str]) -> List[str]:
        tag_set = set(tags)
        conditions = ["The current task has the same goal type and evidence type as the successful source task."]
        if "entity_disambiguation" in tag_set:
            conditions.append("The named entity and relevant alias/title/role can be uniquely identified.")
        if "time_boundary" in tag_set:
            conditions.append("The time window or event boundary is explicit enough to filter candidates.")
        if "structured_data" in tag_set:
            conditions.append("An authoritative structured source can define the candidate set.")
        if "multimedia_or_web_specific" in tag_set:
            conditions.append("The exact source work, episode, video, or media artifact can be verified.")
        return conditions

    def _probes_from_tags(self, tags: List[str]) -> List[Dict[str, str]]:
        probes = [self.TAG_PROBES[tag] for tag in tags if tag in self.TAG_PROBES]
        if not probes:
            probes = [
                {
                    "id": "probe_authoritative_evidence",
                    "question": "Does the task require authoritative evidence rather than a generic web summary?",
                    "signal": r"谁|什么|哪个|多少|是否|哪",
                }
            ]
        return [dict(probe) for probe in probes]

    def _checkpoints_from_tags(self, tags: List[str]) -> List[str]:
        tag_set = set(tags)
        checkpoints = ["Before finalizing, cite or record the concrete evidence source that determined the answer."]
        if "entity_disambiguation" in tag_set:
            checkpoints.append("Check that all aliases and same-name entities have been ruled out.")
        if "time_boundary" in tag_set:
            checkpoints.append("Check every candidate against the exact time boundary.")
        if "counting_or_calculation" in tag_set:
            checkpoints.append("List the candidate set before counting, and recount after exclusions.")
        if "structured_data" in tag_set:
            checkpoints.append("Compare at least two sources when structured lists disagree.")
        if "sequence_or_order" in tag_set:
            checkpoints.append("Confirm that the source order matches the order requested in the question.")
        return checkpoints

    def _abort_conditions_from_tags(self, tags: List[str]) -> List[str]:
        tag_set = set(tags)
        aborts = ["Abort or downgrade this memory if the current source definition differs from the question wording."]
        if "entity_disambiguation" in tag_set:
            aborts.append("Abort if entity aliases, temporary roles, or same-name entities cannot be resolved.")
        if "counting_or_calculation" in tag_set:
            aborts.append("Abort if the candidate set cannot be enumerated before the final count.")
        if "multimedia_or_web_specific" in tag_set:
            aborts.append("Abort if the exact media artifact cannot be accessed or verified.")
        return aborts

    def _failure_record(self, trajectory_data: TrajectoryData) -> Dict[str, Any]:
        meta = trajectory_data.metadata or {}
        return {
            "id": str(uuid.uuid4()),
            "query": trajectory_data.query,
            "tags": self._extract_features(trajectory_data.query).get("tags", []),
            "result_summary": self._compact(trajectory_data.result, 320),
            "extracted_answer": self._compact(meta.get("extracted_answer", ""), 120),
            "grader_explanation": self._compact(meta.get("grader_explanation", ""), 240),
            "task_id": meta.get("task_id"),
            "ts": int(time.time()),
        }

    def _abort_conditions_from_failure(self, failure: Dict[str, Any], was_used: bool) -> List[str]:
        lead = "This contract was used and failed" if was_used else "A similar failed case exists"
        tags = ", ".join(failure.get("tags", [])) or "general"
        conditions = [
            f"{lead} on a {tags} task; do not apply it unless all probes pass and the evidence scope is independently checked."
        ]
        explanation = failure.get("grader_explanation")
        if explanation:
            conditions.append(f"Watch for this rejected-answer pattern: {self._compact(explanation, 180)}")
        return conditions

    def _repair_probes_from_failure(self, failure: Dict[str, Any]) -> List[Dict[str, str]]:
        probes = []
        tags = failure.get("tags", [])
        if "entity_disambiguation" in tags:
            probes.append(
                {
                    "id": "probe_failure_entity_scope",
                    "question": "Have same-name entities, aliases, temporary roles, and title variants been excluded?",
                    "signal": r"《[^》]+》|别名|又名|演员|作者|教授|角色|导师|成员|选手|球员|歌手|up主",
                }
            )
        if "counting_or_calculation" in tags:
            probes.append(
                {
                    "id": "probe_failure_count_scope",
                    "question": "Can every counted item be named before producing the number?",
                    "signal": r"名单|列表|成员|论文|奖牌|排名|top|Top|TOP|多少|几|数量|共计",
                }
            )
        if not probes:
            probes.append(
                {
                    "id": "probe_failure_scope_check",
                    "question": "Is the source scope and answer format exactly aligned with the current question?",
                    "signal": r"谁|什么|哪个|多少|几|是否|哪",
                }
            )
        return probes

    def _extract_features(self, query: str) -> Dict[str, Any]:
        text = query or ""
        tags = [tag for tag, pattern in self.TAG_RULES.items() if re.search(pattern, text, flags=re.IGNORECASE)]
        if re.search(r"多少|几|数量|共计|平均|百分|差|计算", text):
            form = "count_or_compute"
        elif re.search(r"哪|谁|什么|哪个", text):
            form = "identify_entity"
        elif re.search(r"是否|对不对|正确", text):
            form = "verify"
        else:
            form = "general"
        return {"tags": tags, "question_form": form}

    def _contract_similarity(self, left: Dict[str, Any], right: Dict[str, Any]) -> float:
        left_tags = set(left.get("tags", []))
        right_tags = set(right.get("tags", []))
        tag_score = len(left_tags & right_tags) / max(1, len(left_tags | right_tags))
        lex_score = self._lexical_overlap(self._contract_search_text(left), self._contract_search_text(right))
        family_score = 1.0 if left.get("task_family") == right.get("task_family") else 0.0
        return round(0.48 * tag_score + 0.34 * lex_score + 0.18 * family_score, 4)

    def _case_overlap(self, contract: Dict[str, Any], failure: Dict[str, Any]) -> float:
        mem_tags = set(contract.get("tags", []))
        fail_tags = set(failure.get("tags", []))
        tag_score = len(mem_tags & fail_tags) / max(1, len(mem_tags | fail_tags))
        lex_score = self._lexical_overlap(self._contract_search_text(contract), failure.get("query", ""))
        return round(0.62 * tag_score + 0.38 * lex_score, 4)

    def _contract_search_text(self, contract: Dict[str, Any]) -> str:
        success_queries = " ".join(item.get("query", "") for item in contract.get("source_successes", []))
        falsifier_queries = " ".join(item.get("query", "") for item in contract.get("falsifiers", []))
        return " ".join(
            [
                str(contract.get("task_family", "")),
                str(contract.get("strategy", "")),
                " ".join(contract.get("preconditions", [])),
                " ".join(probe.get("question", "") for probe in contract.get("probes", [])),
                " ".join(contract.get("checkpoints", [])),
                " ".join(contract.get("abort_conditions", [])),
                " ".join(contract.get("tags", [])),
                success_queries,
                falsifier_queries,
            ]
        )

    def _lexical_overlap(self, a: str, b: str) -> float:
        ta = self._tokens(a)
        tb = self._tokens(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, len(ta | tb))

    def _tokens(self, text: str) -> set:
        lowered = (text or "").lower()
        latin = re.findall(r"[a-z0-9][a-z0-9_.+-]*", lowered)
        cjk = re.findall(r"[\u4e00-\u9fff]{2,}", lowered)
        return set(latin + cjk)

    def _update_usage(self, used_ids: List[str], is_success: bool) -> None:
        id_set = set(used_ids)
        for rec in self.contracts:
            if rec.get("id") not in id_set:
                continue
            rec["usage_count"] = int(rec.get("usage_count", 0)) + 1
            if is_success:
                rec["success_count"] = int(rec.get("success_count", 0)) + 1
            attempts = max(1, int(rec.get("usage_count", 0)))
            success_rate = int(rec.get("success_count", 0)) / attempts
            rec["quality_score"] = round(0.35 + 0.65 * success_rate, 3)
            rec["updated_at"] = int(time.time())

    def _load_store(self) -> None:
        self.contracts = []
        if not os.path.exists(self.contracts_path):
            return
        try:
            with open(self.contracts_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.contracts = data.get("contracts", []) if isinstance(data, dict) else []
        except Exception:
            self.contracts = []

    def _save_store(self) -> None:
        os.makedirs(self.storage_dir, exist_ok=True)
        with open(self.contracts_path, "w", encoding="utf-8") as f:
            json.dump({"contracts": self.contracts}, f, ensure_ascii=False, indent=2)

    def _section(self, title: str, values: List[str]) -> List[str]:
        cleaned = [self._compact(value, 240) for value in values if value]
        if not cleaned:
            return []
        return ["", f"{title}:"] + [f"- {value}" for value in cleaned]

    def _falsifier_public_note(self, failure: Dict[str, Any]) -> str:
        tags = ", ".join(failure.get("tags", [])) or "general"
        answer = failure.get("extracted_answer") or failure.get("result_summary") or ""
        if answer:
            return f"Similar {tags} task failed after an answer pattern like `{self._compact(answer, 80)}`; use only as a boundary."
        return f"Similar {tags} task failed; use only as a boundary."

    def _dedupe_list(self, values: List[str]) -> List[str]:
        seen = set()
        output = []
        for value in values:
            text = self._compact(value, 260)
            key = text.lower()
            if not text or key in seen:
                continue
            seen.add(key)
            output.append(text)
        return output

    def _dedupe_probes(self, probes: List[Dict[str, str]]) -> List[Dict[str, str]]:
        seen = set()
        output = []
        for probe in probes:
            key = probe.get("id") or probe.get("question")
            if not key or key in seen:
                continue
            seen.add(key)
            output.append(probe)
        return output

    def _merge_text(self, old: str, new: str) -> str:
        if not old:
            return new
        if not new or new in old:
            return old
        return self._compact(f"{old} Also: {new}", 700)

    def _compact(self, value: Any, limit: int = 300) -> str:
        if value is None:
            return ""
        text = re.sub(r"\s+", " ", str(value)).strip()
        if len(text) <= limit:
            return text
        return text[: limit - 3].rstrip() + "..."

    def _query_key(self, query: str) -> str:
        return re.sub(r"\s+", " ", query or "").strip().lower()[:240]
