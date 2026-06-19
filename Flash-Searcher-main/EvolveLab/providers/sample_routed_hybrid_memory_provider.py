import json
import os
import re
import uuid
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from ..base_memory import BaseMemoryProvider
from ..config import get_memory_config
from ..memory_types import (
    MemoryItem,
    MemoryItemType,
    MemoryRequest,
    MemoryResponse,
    MemoryStatus,
    MemoryType,
    PROVIDER_MAPPING,
    TrajectoryData,
)


class SampleRoutedHybridMemoryProvider(BaseMemoryProvider):
    """
    Sample-level routed hybrid memory.

    This provider is a first experimental implementation of a MoE-style memory
    router. It does not simply concatenate every memory system. Instead, it
    classifies each incoming task, assigns route weights to memory roles, calls
    only the strongest sub-providers, and updates route statistics after the
    task finishes.
    """

    ROLE_DESCRIPTIONS = {
        "episodic": "past task trajectories and similar-case experience",
        "procedural": "step-by-step checklists, pitfalls, and reusable workflows",
        "semantic_tool": "abstract patterns, verification rules, graph memory, and tool-use memory",
    }

    TAG_RULES = {
        "time_boundary": r"截至|截止|期间|从.+到|至|成立|年|月|202[0-9]|201[0-9]|1949|2009",
        "counting_or_calculation": r"多少|几|计算|平均|差|距离|百分|数量|总共|共计|排名|第二|最高|最低|胜|负|FLOP|GFLOP",
        "entity_disambiguation": r"哪个|哪两个|谁|教授|演员|up主|论文|发表|姓氏|车型|干员|金属|奖牌",
        "multimedia_or_web_specific": r"视频|封面|B站|up主|演员|出场|字幕|图片|音频|专访",
        "structured_data": r"表|排名|站间距|统计|列表|历任|论文|车型|奖牌榜|QS",
        "tool_needed": r"计算|距离|坐标|站间距|熔点|GPU|FLOP|百分|平均|外心|公里|米",
    }

    TAG_ROUTE_BOOSTS = {
        "time_boundary": {"procedural": 0.16, "semantic_tool": 0.10},
        "counting_or_calculation": {"procedural": 0.15, "semantic_tool": 0.14},
        "entity_disambiguation": {"semantic_tool": 0.16, "episodic": 0.07},
        "multimedia_or_web_specific": {"semantic_tool": 0.18, "procedural": 0.09},
        "structured_data": {"semantic_tool": 0.17, "procedural": 0.12},
        "tool_needed": {"semantic_tool": 0.22, "procedural": 0.10},
    }

    def __init__(self, config: Optional[dict] = None):
        super().__init__(MemoryType.SAMPLE_ROUTED_HYBRID_MEMORY, config or {})
        self.storage_dir = self.config.get("storage_dir", "./storage/sample_routed_hybrid_memory")
        self.routing_state_path = self.config.get(
            "routing_state_path",
            os.path.join(self.storage_dir, "routing_state.json"),
        )
        self.max_selected_providers = int(self.config.get("max_selected_providers", 2))
        self.min_route_weight = float(self.config.get("min_route_weight", 0.18))
        self.enable_in_phase_routing = bool(self.config.get("enable_in_phase_routing", False))
        self.pass_api_memories = bool(self.config.get("pass_api_memories", False))
        self.provider_roles = self.config.get(
            "provider_roles",
            {
                "episodic": "agent_kb",
                "procedural": "dynamic_cheatsheet",
                "semantic_tool": "cerebra_fusion_memory",
            },
        )
        self.provider_storage_overrides = self.config.get("provider_storage_overrides", {})
        self.model = self.config.get("model")
        self.providers: Dict[str, BaseMemoryProvider] = {}
        self.state: Dict[str, Any] = {}
        self.active_routes: Dict[str, Dict[str, Any]] = {}

    def initialize(self) -> bool:
        os.makedirs(self.storage_dir, exist_ok=True)
        self.state = self._load_state()

        ok = True
        for role, provider_name in self.provider_roles.items():
            provider = self._load_subprovider(provider_name)
            if provider is None:
                ok = False
                continue
            self.providers[role] = provider

        return ok and bool(self.providers)

    def provide_memory(self, request: MemoryRequest) -> MemoryResponse:
        if request.status == MemoryStatus.IN and not self.enable_in_phase_routing:
            return MemoryResponse(
                memories=[],
                memory_type=self.memory_type,
                total_count=0,
                request_id=str(uuid.uuid4()),
            )

        features = self._extract_features(request.query)
        route_weights = self._route_weights(features)
        selected_roles = self._select_roles(route_weights)
        failure_notes = self._similar_failure_notes(features)
        request_id = str(uuid.uuid4())

        routed_memories: List[MemoryItem] = []
        route_observations = []
        api_memories: List[MemoryItem] = []

        for role in selected_roles:
            provider = self.providers.get(role)
            if not provider:
                continue

            try:
                response = provider.provide_memory(request)
            except Exception as exc:
                route_observations.append({
                    "role": role,
                    "provider": self.provider_roles.get(role),
                    "error": str(exc),
                    "items": 0,
                })
                continue

            items = response.memories or []
            route_observations.append({
                "role": role,
                "provider": self.provider_roles.get(role),
                "items": len(items),
                "weight": route_weights.get(role, 0.0),
            })

            for item in items:
                if item.type == MemoryItemType.API and self.pass_api_memories:
                    item.metadata = dict(item.metadata or {})
                    item.metadata.update({
                        "routed_role": role,
                        "route_weight": route_weights.get(role, 0.0),
                    })
                    api_memories.append(item)
                elif item.content:
                    routed_memories.append(item)

        router_text = self._compose_router_guidance(
            request=request,
            features=features,
            selected_roles=selected_roles,
            route_weights=route_weights,
            memories=routed_memories,
            observations=route_observations,
            failure_notes=failure_notes,
        )

        self.active_routes[self._query_key(request.query)] = {
            "request_id": request_id,
            "query": request.query,
            "features": features,
            "selected_roles": selected_roles,
            "route_weights": route_weights,
            "observations": route_observations,
            "timestamp": datetime.now().isoformat(),
        }

        memories: List[MemoryItem] = []
        if router_text:
            memories.append(MemoryItem(
                id=f"sample_routed_hybrid_{request_id}",
                content=router_text,
                metadata={
                    "kind": "sample_routed_hybrid",
                    "features": features,
                    "selected_roles": selected_roles,
                    "route_weights": route_weights,
                    "observations": route_observations,
                },
                score=max(route_weights.values()) if route_weights else 0.0,
                type=MemoryItemType.TEXT,
            ))
        memories.extend(api_memories)

        return MemoryResponse(
            memories=memories,
            memory_type=self.memory_type,
            total_count=len(memories),
            request_id=request_id,
        )

    def take_in_memory(self, trajectory_data: TrajectoryData) -> Tuple[bool, str]:
        query_key = self._query_key(trajectory_data.query)
        decision = self.active_routes.get(query_key)
        if decision is None:
            features = self._extract_features(trajectory_data.query)
            route_weights = self._route_weights(features)
            decision = {
                "query": trajectory_data.query,
                "features": features,
                "selected_roles": self._select_roles(route_weights),
                "route_weights": route_weights,
                "observations": [],
                "timestamp": datetime.now().isoformat(),
            }

        is_success = self._is_success(trajectory_data)
        self._update_route_state(decision, is_success)

        sub_results = []
        if is_success:
            for role in decision.get("selected_roles", []):
                provider = self.providers.get(role)
                if not provider:
                    continue
                try:
                    success, message = provider.take_in_memory(trajectory_data)
                    sub_results.append(f"{role}:{'ok' if success else 'skip'}:{message[:120]}")
                except Exception as exc:
                    sub_results.append(f"{role}:error:{str(exc)[:120]}")
        else:
            self._record_failure_case(decision, trajectory_data)

        self._save_state()
        outcome = "success" if is_success else "failure"
        return True, f"route updated ({outcome}); subproviders={'; '.join(sub_results) if sub_results else 'none'}"

    def _load_subprovider(self, provider_name: str) -> Optional[BaseMemoryProvider]:
        try:
            memory_type = MemoryType(provider_name)
            class_name, module_name = PROVIDER_MAPPING[memory_type]
            module = __import__(f"EvolveLab.providers.{module_name}", fromlist=[class_name])
            provider_class = getattr(module, class_name)

            config = deepcopy(get_memory_config(memory_type))
            config.update(deepcopy(self.provider_storage_overrides.get(provider_name, {})))
            if self.model is not None:
                config["model"] = self.model

            provider = provider_class(config=config)
            if not provider.initialize():
                print(f"[SampleRoutedHybrid] Failed to initialize subprovider: {provider_name}")
                return None
            return provider
        except Exception as exc:
            print(f"[SampleRoutedHybrid] Failed to load subprovider {provider_name}: {exc}")
            return None

    def _extract_features(self, query: str) -> Dict[str, Any]:
        text = query or ""
        tags = []
        for tag, pattern in self.TAG_RULES.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                tags.append(tag)

        return {
            "tags": tags,
            "length": len(text),
            "has_numeric_signal": bool(re.search(r"\d|一|二|三|四|五|六|七|八|九|十|百|千|万", text)),
            "question_form": self._question_form(text),
        }

    def _question_form(self, text: str) -> str:
        if re.search(r"多少|几|数量|共计|平均|百分|差", text):
            return "count_or_compute"
        if re.search(r"哪|谁|什么|哪个", text):
            return "identify_entity"
        if re.search(r"是否|对不对|正确", text):
            return "verify"
        return "general"

    def _route_weights(self, features: Dict[str, Any]) -> Dict[str, float]:
        weights = {
            "episodic": 0.28,
            "procedural": 0.34,
            "semantic_tool": 0.38,
        }

        for tag in features.get("tags", []):
            for role, boost in self.TAG_ROUTE_BOOSTS.get(tag, {}).items():
                weights[role] = weights.get(role, 0.0) + boost

        form = features.get("question_form")
        if form == "count_or_compute":
            weights["procedural"] += 0.10
            weights["semantic_tool"] += 0.08
        elif form == "identify_entity":
            weights["episodic"] += 0.06
            weights["semantic_tool"] += 0.08
        elif form == "verify":
            weights["semantic_tool"] += 0.12

        for role in list(weights):
            weights[role] += self._historical_adjustment(role, features.get("tags", []))

        return self._normalize(weights)

    def _historical_adjustment(self, role: str, tags: List[str]) -> float:
        adjustment = 0.0
        role_stats = self.state.get("role_stats", {}).get(role, {})
        adjustment += self._score_adjustment(role_stats, scale=0.10)

        tag_stats = self.state.get("tag_role_stats", {})
        for tag in tags:
            adjustment += self._score_adjustment(tag_stats.get(tag, {}).get(role, {}), scale=0.07)
        return adjustment

    def _score_adjustment(self, stats: Dict[str, Any], scale: float) -> float:
        attempts = int(stats.get("attempts", 0) or 0)
        successes = int(stats.get("successes", 0) or 0)
        if attempts < 2:
            return 0.0
        smoothed_rate = (successes + 1) / (attempts + 2)
        return (smoothed_rate - 0.5) * scale

    def _normalize(self, weights: Dict[str, float]) -> Dict[str, float]:
        clipped = {role: max(0.01, value) for role, value in weights.items() if role in self.providers or not self.providers}
        total = sum(clipped.values()) or 1.0
        return {role: round(value / total, 4) for role, value in clipped.items()}

    def _select_roles(self, weights: Dict[str, float]) -> List[str]:
        ranked = sorted(weights.items(), key=lambda item: item[1], reverse=True)
        selected = [role for role, weight in ranked if weight >= self.min_route_weight and role in self.providers]
        if not selected:
            selected = [role for role, _ in ranked[:1] if role in self.providers]
        return selected[: self.max_selected_providers]

    def _compose_router_guidance(
        self,
        request: MemoryRequest,
        features: Dict[str, Any],
        selected_roles: List[str],
        route_weights: Dict[str, float],
        memories: List[MemoryItem],
        observations: List[Dict[str, Any]],
        failure_notes: List[str],
    ) -> str:
        if not selected_roles and not memories:
            return ""

        selected_text = ", ".join(
            f"{role}={route_weights.get(role, 0):.2f}"
            for role in selected_roles
        )
        tag_text = ", ".join(features.get("tags", [])) or "general"

        parts = [
            "[Sample-Routed Hybrid Memory]",
            f"Task features: {tag_text}; question_form={features.get('question_form')}.",
            f"Selected memory routes: {selected_text}.",
            "Routing policy: use episodic memory for similar cases, procedural memory for steps/checklists, and semantic/tool memory for verification, disambiguation, structured data, and calculation.",
        ]

        for role in selected_roles:
            parts.append(f"- {role}: {self.ROLE_DESCRIPTIONS.get(role, role)}")

        child_blocks = []
        for item in memories[:4]:
            content = str(item.content).strip()
            if not content:
                continue
            metadata = item.metadata or {}
            source = metadata.get("kind") or metadata.get("source") or item.id
            child_blocks.append(f"[{source}]\n{content[:1400]}")

        if child_blocks:
            parts.append("\nRouted memory contents:")
            parts.extend(child_blocks)
        else:
            parts.append("No concrete sub-memory was retrieved yet; follow the route policy as a lightweight checklist.")

        if observations:
            obs_text = "; ".join(
                f"{obs.get('role')}->{obs.get('provider')} items={obs.get('items', 0)}"
                + (f" error={obs.get('error')}" if obs.get("error") else "")
                for obs in observations
            )
            parts.append(f"Route observations: {obs_text}")

        if failure_notes:
            parts.append("\nSimilar failure reminders:")
            parts.extend(f"- {note}" for note in failure_notes[:2])

        return "\n".join(parts)

    def _similar_failure_notes(self, features: Dict[str, Any]) -> List[str]:
        tags = set(features.get("tags", []))
        notes = []
        for failure in reversed(self.state.get("failure_cases", [])):
            failure_tags = set(failure.get("features", {}).get("tags", []))
            if tags and not (tags & failure_tags):
                continue

            query = self._compact_text(failure.get("query", ""), 120)
            result = self._compact_text(failure.get("result", ""), 220)
            metadata = failure.get("metadata", {}) or {}
            golden = self._compact_text(metadata.get("golden_answer", ""), 80)
            extracted = self._compact_text(metadata.get("extracted_answer", ""), 80)

            note = f"Past similar failure: {query}"
            if extracted:
                note += f"; wrong extracted answer: {extracted}"
            elif result and result != "None":
                note += f"; previous result: {result}"
            if golden:
                note += f"; expected answer: {golden}"
            note += ". Re-check source scope, title definitions, time boundary, and whether a tie is actually accepted."
            notes.append(note)
            if len(notes) >= 2:
                break
        return notes

    def _compact_text(self, value: Any, limit: int) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 3)] + "..."

    def _update_route_state(self, decision: Dict[str, Any], is_success: bool) -> None:
        self.state.setdefault("role_stats", {})
        self.state.setdefault("tag_role_stats", {})
        self.state.setdefault("decisions", [])

        selected_roles = decision.get("selected_roles", [])
        tags = decision.get("features", {}).get("tags", [])

        for role in selected_roles:
            stats = self.state["role_stats"].setdefault(role, {"attempts": 0, "successes": 0})
            stats["attempts"] += 1
            if is_success:
                stats["successes"] += 1

            for tag in tags:
                tag_bucket = self.state["tag_role_stats"].setdefault(tag, {})
                tag_stats = tag_bucket.setdefault(role, {"attempts": 0, "successes": 0})
                tag_stats["attempts"] += 1
                if is_success:
                    tag_stats["successes"] += 1

        self.state["decisions"].append({
            "query": decision.get("query", ""),
            "features": decision.get("features", {}),
            "selected_roles": selected_roles,
            "route_weights": decision.get("route_weights", {}),
            "success": bool(is_success),
            "timestamp": datetime.now().isoformat(),
        })
        self.state["decisions"] = self.state["decisions"][-200:]

    def _record_failure_case(self, decision: Dict[str, Any], trajectory_data: TrajectoryData) -> None:
        self.state.setdefault("failure_cases", [])
        self.state["failure_cases"].append({
            "query": trajectory_data.query,
            "selected_roles": decision.get("selected_roles", []),
            "features": decision.get("features", {}),
            "metadata": trajectory_data.metadata or {},
            "result": str(trajectory_data.result)[:1000],
            "timestamp": datetime.now().isoformat(),
        })
        self.state["failure_cases"] = self.state["failure_cases"][-100:]

    def _is_success(self, trajectory_data: TrajectoryData) -> bool:
        metadata = trajectory_data.metadata or {}
        if "is_correct" in metadata:
            return metadata["is_correct"] is True
        if "success" in metadata:
            return metadata["success"] is True
        if "task_success" in metadata:
            return metadata["task_success"] is True
        return False

    def _query_key(self, query: str) -> str:
        return re.sub(r"\s+", " ", query or "").strip()[:500]

    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.routing_state_path):
            try:
                with open(self.routing_state_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "role_stats": {},
            "tag_role_stats": {},
            "decisions": [],
            "failure_cases": [],
        }

    def _save_state(self) -> None:
        os.makedirs(os.path.dirname(self.routing_state_path), exist_ok=True)
        with open(self.routing_state_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
