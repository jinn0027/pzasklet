import datetime
import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from nl_search import NaturalLanguageSearchEngine


_SLOT_TOKEN_PATTERN = re.compile(r"'\[([A-Z0-9_]+)\]'|\[([A-Z0-9_]+)\]")
ChatRouteAction = Literal["chat_only", "slot_search", "semantic_search"]

_DAYS_JP = ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"]
_DAY_MAP = {
    "月": "月曜日",
    "火": "火曜日",
    "水": "水曜日",
    "木": "木曜日",
    "金": "金曜日",
    "土": "土曜日",
    "日": "日曜日",
}


def _parse_back_or_index(raw_input: str, max_len: int) -> Tuple[bool, Optional[int]]:
    """
    戻り判定とインデックス変換を共通化する。
    - 空文字（Enterのみ）または '-1'（全角含む）の場合は back=True, idx=None を返す。
    - 0 〜 max_len-1 の整数なら back=False, idx=int を返す。
    - それ以外は back=False, idx=None を返す（呼び出し元で無効扱い）。
    """
    norm = unicodedata.normalize("NFKC", raw_input).strip()
    norm = norm.replace("ー", "-").replace("−", "-").replace("―", "-")
    if norm == "" or norm == "-1":
        return True, None
    try:
        idx = int(norm)
    except ValueError:
        return False, None
    if 0 <= idx < max_len:
        return False, idx
    return False, None


def _summarize_courses_df(courses_df: pd.DataFrame, max_items: int = 5) -> str:
    """検索結果DataFrameから、会話履歴・文脈ブロック用の事実要約を作る。"""
    parts: List[str] = []
    for _, row in courses_df.head(max_items).iterrows():
        cid = str(row.get("course_id", "")).strip()
        title = str(row.get("title", "")).strip()
        dow = (
            str(row.get("day_of_week", "")).strip()
            if "day_of_week" in row and pd.notna(row["day_of_week"])
            else ""
        )
        per = (
            str(row.get("period", "")).strip()
            if "period" in row and pd.notna(row["period"])
            else ""
        )
        room = (
            str(row.get("room_id", "")).strip()
            if "room_id" in row and pd.notna(row["room_id"])
            else ""
        )

        sched_info: List[str] = []
        if dow or per:
            sched_info.append(f"{dow}{per}限".strip())
        if room:
            sched_info.append(f"教室:{room}")
        meta_str = f"（{' / '.join(sched_info)}）" if sched_info else ""
        parts.append(f"{title} [{cid}]{meta_str}")

    more_str = (
        f"ほか{len(courses_df) - max_items}件"
        if len(courses_df) > max_items
        else ""
    )
    return f"{'、'.join(parts)}{more_str}".strip()


@dataclass
class RetrievedTurn:
    role: str
    content: str
    score: float


class SessionConversationRAG:
    """セッション内の会話ログを埋め込みベクトル化し、関連する過去発話を検索する軽量RAG。"""

    def __init__(self, embed_model: Optional[SentenceTransformer]) -> None:
        self.embed_model = embed_model
        self.entries: List[Dict[str, str]] = []
        self.embeddings: Optional[np.ndarray] = None

    def add_turn(self, role: str, content: str) -> None:
        text = content.strip()
        if not text or self.embed_model is None:
            return
        vec = self.embed_model.encode(
            text, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm

        self.entries.append({"role": role, "content": text})
        row = vec.reshape(1, -1)
        if self.embeddings is None or self.embeddings.size == 0:
            self.embeddings = row
        else:
            self.embeddings = np.vstack([self.embeddings, row])

    def retrieve(
        self,
        query: str,
        exclude_recent: int = 6,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> List[RetrievedTurn]:
        if (
            self.embed_model is None
            or self.embeddings is None
            or len(self.entries) <= exclude_recent
        ):
            return []

        q_vec = self.embed_model.encode(
            query, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        past_end = len(self.entries) - exclude_recent
        past_vecs = self.embeddings[:past_end]
        scores = past_vecs @ q_vec

        ranked_indices = np.argsort(-scores)
        hits: List[RetrievedTurn] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score >= min_score:
                item = self.entries[int(idx)]
                hits.append(
                    RetrievedTurn(
                        role=item["role"],
                        content=item["content"],
                        score=score,
                    )
                )
        return hits

    def format_retrieved_block(
        self,
        query: str,
        exclude_recent: int = 6,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> str:
        hits = self.retrieve(
            query=query,
            exclude_recent=exclude_recent,
            top_k=top_k,
            min_score=min_score,
        )
        if not hits:
            return "なし"
        return "\n".join(
            f"- ({h.score:.2f}) {h.role}: {h.content}" for h in hits
        )


@dataclass
class CourseSnapshot:
    """直前に注目・選択した授業の主要属性を保持するスナップショット。"""

    course_id: str
    title: str
    instructor_name: Optional[str] = None
    day_of_week: Optional[str] = None
    period: Optional[str] = None
    room_id: Optional[str] = None


def build_course_snapshot(
    conn: sqlite3.Connection, course_id: str, title: str
) -> CourseSnapshot:
    """DBから選択授業の担当教員・曜日・時限・教室を取得してCourseSnapshotを作る。"""
    snap = CourseSnapshot(course_id=course_id, title=title)
    try:
        inst_df = pd.read_sql(
            "SELECT U.last_name, U.first_name "
            "FROM Course C JOIN User U ON C.user_id__instructor = U.user_id "
            "WHERE C.course_id = ?",
            conn,
            params=[course_id],
        )
        if not inst_df.empty:
            last_name = str(inst_df.iloc[0].get("last_name") or "").strip()
            first_name = str(inst_df.iloc[0].get("first_name") or "").strip()
            full_name = f"{last_name} {first_name}".strip()
            if full_name:
                snap.instructor_name = full_name

        sched_df = pd.read_sql(
            "SELECT day_of_week, period, room_id "
            "FROM Course_Schedule WHERE course_id = ? LIMIT 1",
            conn,
            params=[course_id],
        )
        if not sched_df.empty:
            dow = sched_df.iloc[0].get("day_of_week")
            per = sched_df.iloc[0].get("period")
            room = sched_df.iloc[0].get("room_id")
            if pd.notna(dow):
                snap.day_of_week = str(dow)
            if pd.notna(per):
                snap.period = str(per)
            if pd.notna(room):
                snap.room_id = str(room)
    except Exception:
        pass
    return snap


@dataclass
class ChatSessionState:
    """チャットモード中の会話履歴と直前の検索コンテキスト・基準曜日を保持する。"""

    history: List[Dict[str, str]] = field(default_factory=list)
    today_day_of_week: Optional[str] = None
    last_course_id: Optional[str] = None
    last_course_title: Optional[str] = None
    last_course_snapshot: Optional[CourseSnapshot] = None
    last_candidates: List[Dict[str, str]] = field(default_factory=list)
    last_search_summary: Optional[str] = None
    last_query: Optional[str] = None
    conversation_rag: Optional[SessionConversationRAG] = None

    def update_explicit_day_if_present(self, text: str) -> None:
        """「今日は日曜日です」のように明言された基準曜日を更新する。"""
        m = re.search(
            r"(?:今日|きょう|本日)(?:は|って)\s*([月火水木金土日])曜?", text
        )
        if m:
            day = _DAY_MAP.get(m.group(1))
            if day:
                self.today_day_of_week = day

    def add_message(self, role: str, content: str, max_messages: int = 8) -> None:
        if role == "user":
            self.update_explicit_day_if_present(content)
        self.history.append({"role": role, "content": content})
        if self.conversation_rag is not None:
            self.conversation_rag.add_turn(role, content)
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def set_selected_course(
        self, conn: sqlite3.Connection, course_id: str, title: str
    ) -> None:
        self.last_course_id = course_id
        self.last_course_title = title
        self.last_course_snapshot = build_course_snapshot(conn, course_id, title)

    def set_candidates_from_df(
        self, courses_df: Optional[pd.DataFrame], limit: int = 5
    ) -> None:
        if courses_df is None or courses_df.empty:
            self.last_candidates = []
            return
        items: List[Dict[str, str]] = []
        for _, row in courses_df.head(limit).iterrows():
            cid = str(row.get("course_id", "")).strip()
            title = str(row.get("title", "")).strip()
            if cid or title:
                items.append({"course_id": cid, "title": title})
        self.last_candidates = items

    def set_candidates_from_items(
        self, raw_items: List[Dict[str, Any]], limit: int = 5
    ) -> None:
        items: List[Dict[str, str]] = []
        for item in raw_items[:limit]:
            cid = str(item.get("course_id", "")).strip()
            title = str(item.get("title", "")).strip()
            if cid or title:
                items.append({"course_id": cid, "title": title})
        self.last_candidates = items

    def format_context_block(self) -> str:
        """ルーターや会話応答に渡す構造化コンテキストブロックを整形する。"""
        lines: List[str] = []

        if self.today_day_of_week:
            lines.append(f"設定されている今日の曜日: {self.today_day_of_week}")

        if self.last_course_snapshot is not None:
            s = self.last_course_snapshot
            lines.append(
                f"直前に注目した授業: {s.title} (ID:{s.course_id}, "
                f"担当:{s.instructor_name or '不明'}, 曜日:{s.day_of_week or '不明'}, "
                f"時限:{s.period or '不明'}, 教室:{s.room_id or '不明'})"
            )
        elif self.last_course_title or self.last_course_id:
            lines.append(
                f"直前に注目した授業: {self.last_course_title or '不明'} ({self.last_course_id or '不明'})"
            )

        if self.last_search_summary:
            lines.append(f"直前の検索結果事実: {self.last_search_summary}")

        if self.last_candidates:
            cand_text = ", ".join(
                f"[{i}] {c['title']} ({c['course_id']})"
                for i, c in enumerate(self.last_candidates)
            )
            lines.append(f"直前の検索候補一覧: {cand_text}")

        if self.last_query:
            lines.append(f"直前の検索クエリ: {self.last_query}")

        return "\n".join(lines) if lines else "なし"


@dataclass
class ChatRouteDecision:
    action: ChatRouteAction
    query_text: str
    reason: str


class ChatSearchBridge:
    """通常の会話と既存の授業検索ルーチン（nl_engine / normalizer）をつなぐ橋渡し。"""

    _PERIOD_RE = re.compile(r"[1-9１-９]\s*(?:限|時間目)")
    _DAY_WITH_CLASS_RE = re.compile(
        r"[月火水木金土日]曜?(?:日)?.*(?:授業|講義|科目|ゼミ|演習|先生|教員|何限|[1-9１-９]\s*限|教室)"
    )
    _RECALL_PREFIX_RE = re.compile(
        r"(?:さっき|さきほど|直前|まえ|前|いま|今)(?:の|に出た|の検索|のやつ)?.*?"
        r"(?:何(?:でしたっけ|だっけ|だった|ですか)|どれ(?:でしたっけ|だっけ|ですか)|何件|いくつ|あった(?:っけ|かな)?)"
    )
    _NEW_ACTION_FROM_RECALL_RE = re.compile(
        r"(?:同じ|似て|類似|ほか|別の|続き|詳しく|もう少し|見たい|選びたい|選んで|一覧)"
    )
    _CONTEXT_REF_WORDS = (
        "今日",
        "きょう",
        "本日",
        "明日",
        "あした",
        "明後日",
        "あさって",
        "昨日",
        "きのう",
        "さっき",
        "さきほど",
        "その",
        "あの",
        "この",
        "さっきの",
        "別の",
        "ほか",
        "同じ",
        "続き",
        "それ",
        "番目",
    )
    _RELATIVE_DAY_WORDS = (
        "今日",
        "きょう",
        "本日",
        "明日",
        "あした",
        "明後日",
        "あさって",
    )
    _SEMANTIC_HINTS = ("似て", "類似", "テーマ", "概要", "どんな内容", "シラバス")
    _SEARCH_HINTS = (
        "授業",
        "講義",
        "科目",
        "先生",
        "教員",
        "担当",
        "時限",
        "何限",
        "教室",
        "単位",
        "評価",
        "探して",
        "探す",
        "調べて",
        "検索",
    )
    _PURE_CHAT_RE = re.compile(
        r"^(?:おはよう|こんにちは|こんばんは|ありがとう|助かる|了解|なるほど|へぇ|そうか|うん|はい|いいえ|雑談|休憩)[。！!？?]*$"
    )

    def __init__(
        self,
        nl_engine: NaturalLanguageSearchEngine,
        normalizer: "CourseSimilarityNormalizer",
    ) -> None:
        self.nl_engine = nl_engine
        self.normalizer = normalizer

    def _has_context_reference(self, text: str) -> bool:
        """相対日付や指示語・省略表現など、直前文脈の補完が必要な語が含まれるか確認する。"""
        return any(w in text for w in self._CONTEXT_REF_WORDS)

    def _has_last_result_context(self, state: ChatSessionState) -> bool:
        return bool(
            state.last_search_summary
            or state.last_candidates
            or state.last_course_snapshot
            or state.last_course_title
        )

    def _is_recall_of_last_result(
        self, text: str, state: ChatSessionState
    ) -> bool:
        """直前に提示した検索結果・候補・授業を確認する質問かどうかを判定する。"""
        if not self._has_last_result_context(state):
            return False
        if self._NEW_ACTION_FROM_RECALL_RE.search(text):
            return False
        return bool(self._RECALL_PREFIX_RE.search(text))

    def _has_direct_search_signal(self, text: str) -> bool:
        """時限指定、授業文脈付きの曜日、またはDBキャッシュ上の既知固有名詞があるかを確認する。"""
        if self._PERIOD_RE.search(text) or self._DAY_WITH_CLASS_RE.search(text):
            return True

        cache = getattr(self.nl_engine, "_entity_cache", None)
        norm_fn = getattr(
            self.nl_engine, "_norm_key", lambda s: str(s).strip().lower()
        )
        norm_text = norm_fn(text)
        if not norm_text or cache is None:
            return False

        for norm_label, _ in getattr(cache, "instructor_entries", []):
            if len(norm_label) >= 2 and norm_label in norm_text:
                return True

        for slot_name, cand_map in getattr(cache, "slot_exact_maps", {}).items():
            if slot_name == "DAY_OF_WEEK":
                continue
            for norm_cand in cand_map.keys():
                min_len = 3 if norm_cand.isascii() and norm_cand.isalnum() else 2
                if len(norm_cand) >= min_len and norm_cand in norm_text:
                    return True

        return False

    def _fallback_resolve_relative_day(
        self, query_text: str, state: ChatSessionState
    ) -> str:
        """query_text に相対日付が残っている場合、確定した基準曜日や直近の会話から補完する。"""
        if not any(w in query_text for w in self._RELATIVE_DAY_WORDS):
            return query_text

        base_day: Optional[str] = state.today_day_of_week
        if not base_day:
            for msg in reversed(state.history):
                m = re.search(
                    r"(?:今日|きょう|本日)(?:は|って)\s*([月火水木金土日])曜?",
                    msg["content"],
                )
                if m:
                    base_day = _DAY_MAP.get(m.group(1))
                    break

        if not base_day:
            base_day = _DAYS_JP[datetime.datetime.now().weekday()]

        idx = _DAYS_JP.index(base_day)
        today_str = _DAYS_JP[idx]
        tomorrow_str = _DAYS_JP[(idx + 1) % 7]
        day_after_str = _DAYS_JP[(idx + 2) % 7]

        out = query_text
        out = re.sub(r"明後日|あさって", day_after_str, out)
        out = re.sub(r"明日|あした", tomorrow_str, out)
        out = re.sub(r"今日|きょう|本日", today_str, out)
        return out

    def _get_past_rag_block(
        self, query_text: str, state: ChatSessionState, exclude_recent: int = 6
    ) -> str:
        if state.conversation_rag is None:
            return "なし"
        return state.conversation_rag.format_retrieved_block(
            query=query_text,
            exclude_recent=exclude_recent,
            top_k=3,
            min_score=0.35,
        )

    def _route_with_llm(
        self, cleaned: str, state: ChatSessionState
    ) -> ChatRouteDecision:
        """会話履歴・過去RAGログ・構造化コンテキストを踏まえ、判定と自己完結クエリ化を行う。"""
        from vllm import SamplingParams

        router_params = SamplingParams(
            temperature=0.0,
            max_tokens=160,
            stop=["<|im_end|>", "\n\n"],
        )
        history_lines = [
            f"{m['role']}: {m['content']}" for m in state.history[-6:]
        ]
        context_block = state.format_context_block()
        rag_query = f"{state.last_query or ''} {cleaned}".strip()
        past_rag_block = self._get_past_rag_block(
            rag_query, state, exclude_recent=6
        )

        system_instruction = (
            "あなたは会話アシスタントのルーターです。直近の会話履歴・関連する過去の会話ログ・"
            "文脈情報・最新発話を見て、授業DBの検索が必要か判定し、JSONオブジェクトのみを出力してください。\n\n"
            "【判定基準】\n"
            "- chat_only: 雑談、挨拶、相槌、感想、授業検索が不要な質問。"
            "また、直前に提示した検索結果・候補一覧・授業の内容を聞き返すだけの質問"
            "（「さっきの授業は何でしたっけ？」「さっき出た候補はどれ？」など）も再検索せず chat_only にしてください。"
            "参照先が文脈情報や会話ログに存在せず特定できない場合も chat_only にして聞き返せるようにしてください。\n"
            "- slot_search: 曜日・時限・教員・教室・単位・評価などの条件や、直前条件の変更・続きで授業を探す場合\n"
            "- semantic_search: 講義テーマ・内容・キーワード・類似授業を探す場合\n\n"
            "【query_text の書き換えルール】\n"
            "1. slot_search または semantic_search の場合、文脈情報や会話履歴・過去の会話ログを踏まえ、"
            "「今日」「明日」「あさって」「その先生」「さっきの授業」「別の曜日」「[0]番目」などの表現を具体化し、"
            "元の代名詞や相対語をそのまま残さず、それ単体で意味が通じる自己完結した検索クエリにしてください。\n"
            "2. 書き換え例:\n"
            '   - 文脈に「設定されている今日の曜日: 日曜日」があり最新発話が「明日の2時間目の授業を教えてください」'
            ' -> query_text: "月曜日の2時間目の授業を教えてください"\n'
            '   - 直前に注目した授業の担当が「山田 太郎」で最新発話が「その先生の別の授業は？」'
            ' -> query_text: "山田 太郎先生の授業を教えてください"\n'
            '   - 直前の検索候補一覧に [1] 情報処理入門 (C102) があり最新発話が「2番目の教室はどこ？」'
            ' -> query_text: "情報処理入門の教室を教えてください"\n'
            "3. chat_only の場合は最新発話をそのまま入れてください。\n\n"
            '出力形式（JSONのみ）: {"action": "chat_only" | "slot_search" | "semantic_search", "query_text": "..."}'
        )

        user_content = (
            f"【文脈情報】\n{context_block}\n\n"
            f"【直近の会話履歴】\n{chr(10).join(history_lines) if history_lines else 'なし'}\n\n"
            f"【関連する過去の会話ログ（直近ウィンドウ外）】\n{past_rag_block}\n\n"
            f"【最新発話】\n{cleaned}"
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ]

        try:
            outputs = self.nl_engine.llm.chat(
                messages, sampling_params=router_params, use_tqdm=False
            )
            raw = outputs[0].outputs[0].text.strip()
            match = re.search(r"\{.*?\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                action = parsed.get("action", "chat_only")
                if action not in ("chat_only", "slot_search", "semantic_search"):
                    action = "chat_only"

                raw_q = parsed.get("query_text")
                q_text = str(raw_q).strip() if raw_q is not None else ""
                if not q_text:
                    q_text = cleaned

                if action in ("slot_search", "semantic_search"):
                    q_text = self._fallback_resolve_relative_day(q_text, state)

                return ChatRouteDecision(action, q_text, "llm_router")
        except Exception:
            pass

        return ChatRouteDecision("chat_only", cleaned, "router_fallback_chat")

    def decide_route(
        self, user_text: str, state: ChatSessionState
    ) -> ChatRouteDecision:
        cleaned = user_text.strip()
        if not cleaned:
            return ChatRouteDecision("chat_only", "", "empty_input")

        if cleaned.startswith("/search ") or cleaned.startswith("/s "):
            q = cleaned.split(" ", 1)[1].strip()
            q = self._fallback_resolve_relative_day(q or cleaned, state)
            return ChatRouteDecision("slot_search", q, "explicit_command")

        if self._PURE_CHAT_RE.match(cleaned):
            return ChatRouteDecision("chat_only", cleaned, "pure_chat")

        if self._is_recall_of_last_result(cleaned, state):
            return ChatRouteDecision(
                "chat_only", cleaned, "recall_last_search_result"
            )

        if any(
            neg in cleaned
            for neg in ("検索しないで", "検索不要", "調べなくていい")
        ):
            return ChatRouteDecision("chat_only", cleaned, "user_declined_search")

        has_ctx_info = bool(
            state.today_day_of_week
            or state.last_course_snapshot
            or state.last_course_id
            or state.last_candidates
            or state.last_search_summary
            or state.last_query
            or len(state.history) > 1
        )
        if self._has_context_reference(cleaned) and (
            self._has_direct_search_signal(cleaned)
            or any(h in cleaned for h in self._SEARCH_HINTS)
            or any(h in cleaned for h in self._SEMANTIC_HINTS)
            or has_ctx_info
        ):
            return self._route_with_llm(cleaned, state)

        if self._has_direct_search_signal(cleaned):
            return ChatRouteDecision(
                "slot_search", cleaned, "matched_slot_or_entity"
            )

        if any(h in cleaned for h in self._SEMANTIC_HINTS):
            return ChatRouteDecision(
                "semantic_search", cleaned, "semantic_keyword"
            )

        if not any(h in cleaned for h in self._SEARCH_HINTS):
            return ChatRouteDecision("chat_only", cleaned, "no_search_keyword")

        return self._route_with_llm(cleaned, state)

    def generate_chat_reply(
        self, user_text: str, state: ChatSessionState
    ) -> str:
        """ChatMLテンプレート(llm.chat)とstopトークンを使い、事実に基づいた自然な会話応答のみを生成する。"""
        from vllm import SamplingParams

        chat_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=128,
            stop=["<|im_end|>", "\nuser:", "\nユーザー:", "\n（※", "（※"],
        )
        ctx_parts: List[str] = []
        if state.today_day_of_week:
            ctx_parts.append(f"設定されている今日の曜日: {state.today_day_of_week}")
        if (
            state.last_course_snapshot
            or state.last_search_summary
            or state.last_candidates
        ):
            ctx_parts.append(f"現在の検索コンテキスト:\n{state.format_context_block()}")

        past_rag_block = self._get_past_rag_block(
            user_text, state, exclude_recent=6
        )
        if past_rag_block != "なし":
            ctx_parts.append(f"関連する過去の会話ログ:\n{past_rag_block}")

        ctx_note = ("\n" + "\n\n".join(ctx_parts)) if ctx_parts else ""

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "あなたは落ち着いた会話相手です。ユーザーの最新メッセージに対して、"
                    "1〜2文の自然な日本語だけで返答してください。"
                    "「設定されている今日の曜日」がある場合はそれを優先してください。"
                    "会話履歴・過去の会話ログ・検索コンテキストに書かれていない授業名・教員名・事実を創作しないでください。"
                    "メタ解説や括弧書きの注釈、次の会話例の創作は一切書かないでください。"
                    f"{ctx_note}"
                ),
            }
        ]
        for m in state.history[-6:]:
            messages.append({"role": m["role"], "content": m["content"]})

        try:
            outputs = self.nl_engine.llm.chat(
                messages, sampling_params=chat_params, use_tqdm=False
            )
            reply = outputs[0].outputs[0].text.strip()
            return reply or "なるほど、そうですね。"
        except Exception as e:
            return f"すみません、会話応答の生成中にエラーが出ました（{e}）。"


class CourseSimilarityNormalizer:
    """
    SentenceTransformer（GLuCoSE-base-ja-v2など）を使用して、
    授業のテキスト（テーマ・概要）の埋め込み生成・コサイン類似度検索を行うクラスです。
    """

    def __init__(
        self,
        model_path: str = "/opt/models/pkshatech/GLuCoSE-base-ja-v2",
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.courses_df = None
        self.course_embeddings = None

        load_kwargs: Dict[str, Any] = {}
        if self.device:
            load_kwargs["device"] = self.device

        try:
            self.model = SentenceTransformer(self.model_path, **load_kwargs)
        except Exception as e:
            try:
                self.model = SentenceTransformer(
                    "paraphrase-multilingual-MiniLM-L12-v2", **load_kwargs
                )
            except Exception as e2:
                raise RuntimeError(
                    f"致命的なエラー: 埋め込みモデルのロードに失敗しました。パス: {model_path}, 詳細: {e} / {e2}"
                ) from e2

    @staticmethod
    def _calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """NumPyを使用して2つのベクトル間のコサイン類似度を計算します。"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def build_course_embeddings(self, conn: sqlite3.Connection) -> None:
        """データベースから全授業を取得し、テーマ・概要を結合したテキストの埋め込みを生成します。"""
        self.courses_df = pd.read_sql(
            "SELECT course_id, title, theme, class_abstract FROM Course WHERE course_id IS NOT NULL",
            conn,
        )
        self.courses_df["text_for_embedding"] = (
            self.courses_df["theme"].fillna("")
            + " "
            + self.courses_df["class_abstract"].fillna("")
        )

        texts = self.courses_df["text_for_embedding"].tolist()
        if texts:
            embeddings = self.model.encode(
                texts, convert_to_numpy=True, show_progress_bar=False
            )
            self.course_embeddings = embeddings.astype(np.float32)
        else:
            self.course_embeddings = np.array([], dtype=np.float32)

    def search_similar_courses(
        self, target_course_id: str, k: int = 10
    ) -> List[Dict[str, Any]]:
        """指定した授業IDに対して、内容（テーマ・概要）が類似している上位k個の授業を返します。"""
        if self.courses_df is None or self.course_embeddings is None:
            return []

        target_matches = self.courses_df[self.courses_df["course_id"] == target_course_id]
        if target_matches.empty:
            return []

        target_idx = target_matches.index[0]
        target_vec = self.course_embeddings[target_idx]

        results = []
        for idx, row in self.courses_df.iterrows():
            vec = self.course_embeddings[idx]
            score = self._calculate_cosine_similarity(target_vec, vec)
            results.append(
                {
                    "course_id": row["course_id"],
                    "title": row["title"],
                    "score": score,
                }
            )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:k]

    def search_by_natural_language(
        self, query_text: str, k: int = 10
    ) -> List[Dict[str, Any]]:
        """自由な自然言語テキストをベクトル化し、類似度の高い授業を上位k個返します。"""
        if (
            self.model is None
            or self.courses_df is None
            or self.course_embeddings is None
        ):
            return []

        query_vec = self.model.encode(
            query_text, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)

        results = []
        for idx, row in self.courses_df.iterrows():
            vec = self.course_embeddings[idx]
            score = self._calculate_cosine_similarity(query_vec, vec)
            results.append(
                {
                    "course_id": row["course_id"],
                    "title": row["title"],
                    "score": score,
                }
            )

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:k]


def load_templates(json_path: str = "query_templates3.json") -> Any:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"テンプレートファイル '{json_path}' が見つかりません。")
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    csv_files = [
        "Course.csv",
        "Course_Schedule.csv",
        "Evaluation_Method.csv",
        "Room.csv",
        "User.csv",
    ]
    for file in csv_files:
        if os.path.exists(file):
            table_name = os.path.splitext(file)[0]
            df = pd.read_csv(file, skiprows=[1, 2])
            df.to_sql(table_name, conn, if_exists="replace", index=False)
    return conn


def bind_template_sql(
    sql_template: str, slots: Dict[str, Any]
) -> Tuple[Optional[str], List[Any], List[str]]:
    """
    テンプレートSQL内の [SLOT] / '[SLOT]' を '?' に変換し、バインド用パラメータリストを返す。
    スロット値が不足している場合は param_sql を None で返す。
    """
    params: List[Any] = []
    missing: List[str] = []

    def _replace_match(match: re.Match) -> str:
        slot_name = match.group(1) or match.group(2)
        if not slot_name:
            return match.group(0)
        val = slots.get(slot_name)
        if val is None or str(val).strip() == "":
            missing.append(slot_name)
            return match.group(0)
        params.append(val)
        return "?"

    bound_sql = _SLOT_TOKEN_PATTERN.sub(_replace_match, sql_template)
    if missing:
        return None, [], missing
    return bound_sql, params, []


def render_template(template_entry: dict, slots: dict) -> tuple[str, str]:
    q = template_entry["question"]
    sql = template_entry["sql"]
    for key, val in slots.items():
        placeholder = f"[{key}]"
        q = q.replace(placeholder, str(val))
        sql = sql.replace(placeholder, str(val))
    return q, sql


def resolve_menu_choice(
    user_input: str,
    menu_options: Dict[str, str],
    embed_model: Optional[SentenceTransformer] = None,
    allow_empty_back: bool = False,
) -> Tuple[Optional[str], float]:
    """
    数字入力を最優先しつつ、日本語や自然言語入力の場合は埋め込みモデルのコサイン類似度で
    メニューの意図をあいまい判定する汎用関数。
    allow_empty_back=True のとき、空文字（Enterのみ）なら '-1' 相当として返す。
    """
    if not user_input or not user_input.strip():
        if allow_empty_back and "-1" in menu_options:
            return "-1", 1.0
        return None, 0.0

    raw_norm = unicodedata.normalize("NFKC", user_input).strip()
    raw_norm = raw_norm.replace("ー", "-").replace("−", "-").replace("―", "-")

    if raw_norm in menu_options:
        return raw_norm, 1.0

    try:
        val = str(int(raw_norm))
        if val in menu_options:
            return val, 1.0
    except ValueError:
        pass

    if embed_model is not None:
        try:
            input_vec = embed_model.encode(
                raw_norm, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)
            best_key = None
            best_score = -1.0

            for key, label in menu_options.items():
                option_vec = embed_model.encode(
                    label, convert_to_numpy=True, show_progress_bar=False
                ).astype(np.float32)

                norm1 = np.linalg.norm(input_vec)
                norm2 = np.linalg.norm(option_vec)
                score = (
                    float(np.dot(input_vec, option_vec) / (norm1 * norm2))
                    if (norm1 > 0 and norm2 > 0)
                    else 0.0
                )

                if score > best_score:
                    best_score = score
                    best_key = key

            if best_score >= 0.45:
                return best_key, best_score
        except Exception:
            pass

    return None, 0.0


def _run_course_attribute_query(
    conn: sqlite3.Connection,
    choice: str,
    target_course_id: str,
) -> Tuple[bool, Dict[str, Any]]:
    q = ""
    sql = ""
    params: List[Any] = []
    meta: Dict[str, Any] = {
        "instructor_id": None,
        "day_of_week": None,
        "period": None,
        "room_id": None,
        "is_content_search": False,
    }

    if choice == "1":
        attr_df = pd.read_sql(
            "SELECT U.user_id FROM Course C JOIN User U ON C.user_id__instructor = U.user_id WHERE C.course_id = ?",
            conn,
            params=[target_course_id],
        )
        if attr_df.empty or attr_df.iloc[0, 0] is None:
            print("担当教員の情報が見つかりませんでした。")
            return False, meta
        meta["instructor_id"] = attr_df.iloc[0, 0]
        q = f"ID: {target_course_id} の授業の担当教員を教えてください。"
        sql = (
            "SELECT U.last_name, U.first_name "
            "FROM Course C JOIN User U ON C.user_id__instructor = U.user_id "
            "WHERE C.course_id = ?"
        )
        params = [target_course_id]

    elif choice == "2":
        attr_df = pd.read_sql(
            "SELECT day_of_week, period FROM Course_Schedule WHERE course_id = ?",
            conn,
            params=[target_course_id],
        )
        if attr_df.empty:
            print("日時の情報が見つかりませんでした。")
            return False, meta
        meta["day_of_week"] = attr_df.iloc[0]["day_of_week"]
        meta["period"] = str(attr_df.iloc[0]["period"])
        q = f"ID: {target_course_id} の授業はいつ行われますか？"
        sql = "SELECT day_of_week, period FROM Course_Schedule WHERE course_id = ?"
        params = [target_course_id]

    elif choice == "3":
        attr_df = pd.read_sql(
            "SELECT room_id FROM Course_Schedule WHERE course_id = ?",
            conn,
            params=[target_course_id],
        )
        if attr_df.empty:
            print("場所の情報が見つかりませんでした。")
            return False, meta
        meta["room_id"] = attr_df.loc[0, "room_id"]
        q = f"ID: {target_course_id} の授業の教室（場所）を教えてください。"
        sql = (
            "SELECT DISTINCT R.building_name, R.room_id "
            "FROM Course_Schedule S JOIN Room R ON S.room_id = R.room_id "
            "WHERE S.course_id = ?"
        )
        params = [target_course_id]

    elif choice == "4":
        q = f"ID: {target_course_id} の授業内容やテーマについて教えてください。"
        sql = "SELECT theme, class_abstract FROM Course WHERE course_id = ?"
        params = [target_course_id]
        meta["is_content_search"] = True

    else:
        print("無効な選択です。")
        return False, meta

    print(f"\n[DEBUG] 自然言語: {q}")
    print(f"[DEBUG] 実行SQL: {sql} | params={params}")

    res = pd.read_sql(sql, conn, params=params)
    print("\n【検索結果】")
    if res.empty:
        print("該当する情報が見つかりませんでした。")
    else:
        print(res.to_string(index=False))

    return True, meta


def _show_similar_courses_and_pick(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    target_course_id: str,
    choice: str,
    meta: Dict[str, Any],
    normalizer: CourseSimilarityNormalizer,
) -> Optional[Tuple[str, str]]:
    if meta["is_content_search"]:
        similar_results = normalizer.search_similar_courses(target_course_id, k=10)
        print("\n【内容（テーマ・概要）が類似している授業一覧 (コサイン類似度順)】")
        if not similar_results:
            print("類似授業が見つかりませんでした。")
            return None

        for rank, res_item in enumerate(similar_results):
            marker = (
                " (※選択中の授業)"
                if res_item["course_id"] == target_course_id
                else ""
            )
            print(
                f"[{rank}] (類似度: {res_item['score']:.4f}) "
                f"{res_item['course_id']}: {res_item['title']}{marker}"
            )

        raw_sel = input(
            "\n気になる授業の番号を選んでください (Enterのみ / -1 で戻る): "
        )
        is_back, s_selected_idx = _parse_back_or_index(
            raw_sel, len(similar_results)
        )
        if is_back:
            return None
        if s_selected_idx is None:
            print("無効な番号です。")
            return None
        selected_item = similar_results[s_selected_idx]
        return selected_item["course_id"], selected_item["title"]

    sim_q = ""
    sim_sql_tmpl = ""
    slots: Dict[str, Any] = {}

    if choice == "1" and meta["instructor_id"]:
        tmpl = template_dict.get("instructor_to_courses", {})
        slots = {"USER_ID": meta["instructor_id"]}
        sim_q, _ = render_template(tmpl, slots)
        sim_sql_tmpl = tmpl.get("sql", "")
    elif choice == "2" and meta["day_of_week"] and meta["period"]:
        tmpl = template_dict.get("schedule_to_courses", {})
        slots = {"DAY_OF_WEEK": meta["day_of_week"], "PERIOD": meta["period"]}
        sim_q, _ = render_template(tmpl, slots)
        sim_sql_tmpl = tmpl.get("sql", "")
    elif choice == "3" and meta["room_id"]:
        tmpl = template_dict.get("room_to_courses", {})
        slots = {"ROOM_ID": meta["room_id"]}
        sim_q, _ = render_template(tmpl, slots)
        sim_sql_tmpl = tmpl.get("sql", "")

    bound_sql, params, _ = bind_template_sql(sim_sql_tmpl, slots)
    print(f"\n[DEBUG] 自然言語: {sim_q}")
    print(f"[DEBUG] 類似授業SQL: {bound_sql} | params={params}")

    if not bound_sql:
        print("属性ベースの類似授業を検索するための情報がありません。")
        return None

    similar_res = pd.read_sql(bound_sql, conn, params=params).reset_index(drop=True)
    print("\n【類似の授業一覧（もとの授業を含む）】")
    if similar_res.empty:
        print("該当する他の授業はありませんでした。")
        return None

    for s_idx, s_row in similar_res.iterrows():
        marker = (
            " (※選択中の授業)" if s_row["course_id"] == target_course_id else ""
        )
        print(f"[{s_idx}] {s_row['course_id']}: {s_row['title']}{marker}")

    raw_sel = input(
        "\n気になる授業の番号を選んでください (Enterのみ / -1 で戻る): "
    )
    is_back, s_selected_idx = _parse_back_or_index(raw_sel, len(similar_res))
    if is_back:
        return None
    if s_selected_idx is None:
        print("無効な番号です。")
        return None
    selected_sim_row = similar_res.loc[s_selected_idx]
    return selected_sim_row["course_id"], selected_sim_row["title"]


def inspect_course(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    target_course_id: str,
    target_title: str,
    normalizer: CourseSimilarityNormalizer,
) -> None:
    INSPECT_MENU = {
        "1": "担当の先生",
        "2": "日時（曜日・時限）",
        "3": "場所（教室）",
        "4": "内容（テーマ・概要）",
        "-1": "終了（Enterのみ / -1 で戻る）",
    }
    SUB_MENU = {
        "1": "担当の先生",
        "2": "日時（曜日・時限）",
        "3": "場所（教室）",
        "4": "内容（テーマ・概要）",
        "5": "類似の授業一覧を表示する",
        "-1": "終了（Enterのみ / -1 で戻る）",
    }

    current_course_id = target_course_id
    current_title = target_title

    while True:
        print(f"\n選択された授業: {current_title} ({current_course_id})")
        print("\n何を知りたいですか？")
        for k, v in INSPECT_MENU.items():
            print(f"  [{k}] {v}")

        raw_input = input("番号を選択してください (Enterのみ / -1 で戻る): ")
        choice, _ = resolve_menu_choice(
            raw_input, INSPECT_MENU, normalizer.model, allow_empty_back=True
        )

        if choice == "-1":
            print("\n--- 前の画面に戻ります ---")
            return

        ok, meta = _run_course_attribute_query(conn, choice or "", current_course_id)
        if not ok:
            continue

        current_choice = choice
        next_course_target: Optional[Tuple[str, str]] = None

        while next_course_target is None:
            print("\n次のアクションを選んでください:")
            for k, v in SUB_MENU.items():
                print(f"  [{k}] {v}")

            raw_sub = input("番号を選択してください (Enterのみ / -1 で戻る): ")
            sub_choice, _ = resolve_menu_choice(
                raw_sub, SUB_MENU, normalizer.model, allow_empty_back=True
            )

            if sub_choice == "-1":
                print("\n--- 前の画面に戻ります ---")
                return

            elif sub_choice in ["1", "2", "3", "4"]:
                sub_ok, new_meta = _run_course_attribute_query(
                    conn, sub_choice, current_course_id
                )
                if sub_ok:
                    current_choice = sub_choice
                    meta = new_meta

            elif sub_choice == "5":
                picked = _show_similar_courses_and_pick(
                    conn,
                    template_dict,
                    current_course_id,
                    current_choice or "",
                    meta,
                    normalizer,
                )
                if picked is not None:
                    next_course_target = picked

            else:
                print("無効な選択です。もう一度入力してください。")

        current_course_id, current_title = next_course_target


def select_course_from_list(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    normalizer: CourseSimilarityNormalizer,
    courses_df: Optional[pd.DataFrame],
) -> Optional[Tuple[str, str]]:
    if courses_df is None or courses_df.empty:
        print("該当する授業がありません。")
        return None

    reset_df = courses_df.reset_index(drop=True)
    print("\n=== 授業一覧 ===")
    for idx, row in reset_df.iterrows():
        print(f"[{idx}] {row['course_id']}: {row['title']}")

    raw_sel = input(
        "\n授業の番号を選んでください (Enterのみ / -1 で戻る): "
    )
    is_back, selected_idx = _parse_back_or_index(raw_sel, len(reset_df))
    if is_back:
        return None
    if selected_idx is None:
        print("無効な番号です。")
        return None

    selected_row = reset_df.loc[selected_idx]
    target_course_id = selected_row["course_id"]
    target_title = selected_row["title"]

    inspect_course(conn, template_dict, target_course_id, target_title, normalizer)
    return str(target_course_id), str(target_title)


def run_conversational_search_loop(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    nl_engine: NaturalLanguageSearchEngine,
    normalizer: CourseSimilarityNormalizer,
) -> None:
    """
    まずは通常の会話を行い、会話の途中で検索が必要になったときだけ
    既存の検索ルーチン（nl_engine / normalizer）へつなぐ対話ループ。
    """
    state = ChatSessionState(
        conversation_rag=SessionConversationRAG(normalizer.model)
    )
    bridge = ChatSearchBridge(nl_engine=nl_engine, normalizer=normalizer)

    print("\n=== 自然対話モード（まずは普通に会話します） ===")
    print("・雑談や相談はそのまま話しかけてください（DB検索はしません）。")
    print("・途中で授業や条件を聞きたくなったら、そのまま条件やテーマを話しかけるか '/search <条件>' を使ってください。")
    print("・'/exit' または '終了' でトップメニューに戻ります。\n")

    while True:
        try:
            user_text = input("あなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n--- トップメニューに戻ります ---")
            return

        if not user_text:
            continue

        if user_text in ("/exit", "/quit", "終了", "メニューに戻る"):
            print("\n--- トップメニューに戻ります ---")
            return

        state.add_message("user", user_text)
        decision = bridge.decide_route(user_text, state)

        if decision.query_text != user_text:
            print(
                f"[DEBUG] ルーター補完クエリ: 「{user_text}」 -> 「{decision.query_text}」"
            )

        if decision.action == "chat_only":
            reply = bridge.generate_chat_reply(user_text, state)
            print(f"\nアシスタント> {reply}\n")
            state.add_message("assistant", reply)
            continue

        state.last_query = decision.query_text

        if decision.action == "semantic_search":
            print(
                f"\n[検索へ切り替え] テーマ・内容の類似度検索を実行します: 「{decision.query_text}」"
            )
            results = normalizer.search_by_natural_language(
                decision.query_text, k=5
            )
            if not results:
                state.last_candidates = []
                state.last_search_summary = None
                msg = "関連しそうな授業は見つかりませんでした。別の言い方で話しかけてみてください。"
                print(f"アシスタント> {msg}\n")
                state.add_message("assistant", msg)
                continue

            state.set_candidates_from_items(results, limit=5)
            cand_fact = "、".join(
                f"{item['title']} [{item['course_id']}]" for item in results[:5]
            )
            state.last_search_summary = (
                f"「{decision.query_text}」の類似検索結果（{len(results)}件）: {cand_fact}"
            )

            print("\n【関連しそうな授業候補】")
            for idx, item in enumerate(results):
                print(
                    f"  [{idx}] (類似度: {item['score']:.4f}) "
                    f"{item['course_id']}: {item['title']}"
                )

            pick = input(
                "詳細を見る授業番号を入力（Enterのみ / -1 で会話へ戻る）: "
            )
            is_back, p_idx = _parse_back_or_index(pick, len(results))
            if not is_back and p_idx is not None:
                chosen = results[p_idx]
                state.set_selected_course(
                    conn, str(chosen["course_id"]), str(chosen["title"])
                )
                inspect_course(
                    conn,
                    template_dict,
                    chosen["course_id"],
                    chosen["title"],
                    normalizer,
                )
                print("\n--- 会話モードに戻りました ---")

            state.add_message(
                "assistant",
                f"「{decision.query_text}」に関連しそうな授業（{len(results)}件）が見つかりました: {cand_fact}",
            )
            continue

        print(
            f"\n[検索へ切り替え] 条件検索ルーチンを実行します: 「{decision.query_text}」"
        )
        courses_res, message = nl_engine.process_query(decision.query_text)
        print(f"\nアシスタント> {message}")

        if courses_res is None or courses_res.empty:
            state.last_candidates = []
            state.last_search_summary = None
            state.add_message("assistant", f"{message}（そのまま会話を続けられます）")
            continue

        state.set_candidates_from_df(courses_res, limit=5)
        fact_summary = _summarize_courses_df(courses_res, max_items=5)
        state.last_search_summary = (
            f"「{decision.query_text}」の検索結果（{len(courses_res)}件）: {fact_summary}"
        )

        if len(courses_res) == 1:
            only_row = courses_res.iloc[0]
            state.set_selected_course(
                conn, str(only_row["course_id"]), str(only_row["title"])
            )

        picked_course = select_course_from_list(
            conn, template_dict, normalizer, courses_res
        )
        if picked_course is not None:
            state.set_selected_course(conn, picked_course[0], picked_course[1])
            print("\n--- 会話モードに戻りました ---")

        state.add_message(
            "assistant",
            f"「{decision.query_text}」の検索結果（{len(courses_res)}件）が見つかりました: {fact_summary}",
        )


def _select_from_lookup_table(
    conn: sqlite3.Connection,
    sql: str,
    header_title: str,
    empty_message: str,
    prompt_message: str,
    format_row: Callable[[int, pd.Series], str],
) -> Optional[pd.Series]:
    df = pd.read_sql(sql, conn)
    if df.empty:
        print(empty_message)
        return None

    reset_df = df.reset_index(drop=True)
    print(f"\n{header_title}")
    for idx, row in reset_df.iterrows():
        print(format_row(int(idx), row))

    raw_sel = input(f"\n{prompt_message} (Enterのみ / -1 で戻る): ")
    is_back, selected_idx = _parse_back_or_index(raw_sel, len(reset_df))
    if is_back:
        return None
    if selected_idx is None:
        print("無効な番号です。")
        return None
    return reset_df.loc[selected_idx]


def _run_template_course_search(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    normalizer: CourseSimilarityNormalizer,
    template_key: str,
    slots: Dict[str, Any],
) -> None:
    tmpl = template_dict.get(template_key)
    if not tmpl:
        print(f"テンプレート '{template_key}' が見つかりません。")
        return

    q, _ = render_template(tmpl, slots)
    bound_sql, params, missing = bind_template_sql(tmpl.get("sql", ""), slots)
    if missing or not bound_sql:
        print(f"スロット値が不足しています: {', '.join(missing)}")
        return

    print(f"\n[DEBUG] 自然言語: {q}")
    print(f"[DEBUG] 実行SQL: {bound_sql} | params={params}")

    courses_res = pd.read_sql(bound_sql, conn, params=params)
    select_course_from_list(conn, template_dict, normalizer, courses_res)


def main() -> None:
    try:
        raw_templates = load_templates("query_templates3.json")
    except Exception as e:
        print(f"エラー: {e}")
        return

    if isinstance(raw_templates, dict):
        body_source = raw_templates.get("templates", raw_templates)
        if isinstance(body_source, dict):
            template_dict = {
                k: v for k, v in body_source.items() if k not in ["slots"]
            }
        elif isinstance(body_source, list):
            template_dict = {t["id"]: t for t in body_source if "id" in t}
        else:
            template_dict = {}
    elif isinstance(raw_templates, list):
        template_dict = {t["id"]: t for t in raw_templates if "id" in t}
    else:
        template_dict = {}

    conn = init_db()
    print("--- 授業情報検索システム (pzasklet 統合版 / system4) ---")

    target_device = os.environ.get("TARGET_DEVICE", None)
    model_path = os.environ.get(
        "AVAILABLE_MODEL_PATH", "/opt/models/Qwen/Qwen3-4B-Instruct-2507"
    )

    nl_engine = NaturalLanguageSearchEngine(
        conn=conn,
        template_dict=template_dict,
        model_path=model_path,
        device=target_device,
    )

    embed_model_path = os.environ.get(
        "EMBEDDING_MODEL_PATH", "/opt/models/pkshatech/GLuCoSE-base-ja-v2"
    )
    print(
        f"埋め込みモデル ({embed_model_path}) をロードし、授業テキストのベクトルを生成中..."
    )
    try:
        normalizer = CourseSimilarityNormalizer(
            model_path=embed_model_path, device=target_device
        )
        normalizer.build_course_embeddings(conn)
        print("準備完了しました。\n")
    except Exception as e:
        print(f"モデルの初期化またはベクトル生成に失敗しました: {e}")
        return

    TOP_MENU = {
        "0": "授業一覧から選ぶ",
        "1": "日時一覧から選んで授業を表示する",
        "2": "場所一覧から選んで授業を表示する",
        "3": "先生一覧から選んで授業を表示する",
        "4": "自由な文章・キーワードで探す (GLuCoSE類似度検索)",
        "5": "条件を自然言語で指定して探す (テンプレート＋スロット充填)",
        "6": "🔄 システムプロセスをリフレッシュ（LLM暴走・エラー復旧）",
        "7": "💬 普通におしゃべりしながら必要なときだけ検索する",
        "-1": "システム終了",
    }

    while True:
        print("\n=== トップメニュー: 検索の切り口を選んでください ===")
        for k, v in TOP_MENU.items():
            print(f"  [{k}] {v}")

        raw_top_choice = input("番号を選択してください (数字/日本語入力可): ")
        top_choice, _ = resolve_menu_choice(
            raw_top_choice, TOP_MENU, normalizer.model
        )

        if top_choice == "-1":
            print("\nシステムを終了します。")
            break

        elif top_choice == "0":
            select_course_from_list(
                conn, template_dict, normalizer, normalizer.courses_df
            )

        elif top_choice == "1":
            sel_sched = _select_from_lookup_table(
                conn=conn,
                sql="SELECT DISTINCT day_of_week, period FROM Course_Schedule ORDER BY day_of_week, period",
                header_title="=== 日時一覧 ===",
                empty_message="日時の情報が見つかりませんでした。",
                prompt_message="日時の番号を選んでください",
                format_row=lambda idx, row: f"[{idx}] 曜日: {row['day_of_week']}, 時限: {row['period']}",
            )
            if sel_sched is not None:
                _run_template_course_search(
                    conn=conn,
                    template_dict=template_dict,
                    normalizer=normalizer,
                    template_key="schedule_to_courses",
                    slots={
                        "DAY_OF_WEEK": sel_sched["day_of_week"],
                        "PERIOD": sel_sched["period"],
                    },
                )

        elif top_choice == "2":
            sel_room = _select_from_lookup_table(
                conn=conn,
                sql="SELECT DISTINCT R.room_id, R.building_name FROM Course_Schedule S JOIN Room R ON S.room_id = R.room_id ORDER BY R.room_id",
                header_title="=== 場所一覧 ===",
                empty_message="場所の情報が見つかりませんでした。",
                prompt_message="場所の番号を選んでください",
                format_row=lambda idx, row: f"[{idx}] 教室: {row['room_id']} ({row['building_name']})",
            )
            if sel_room is not None:
                _run_template_course_search(
                    conn=conn,
                    template_dict=template_dict,
                    normalizer=normalizer,
                    template_key="room_to_courses",
                    slots={"ROOM_ID": sel_room["room_id"]},
                )

        elif top_choice == "3":
            sel_inst = _select_from_lookup_table(
                conn=conn,
                sql="SELECT DISTINCT U.user_id, U.last_name, U.first_name FROM Course C JOIN User U ON C.user_id__instructor = U.user_id ORDER BY U.last_name",
                header_title="=== 先生一覧 ===",
                empty_message="先生の情報が見つかりませんでした。",
                prompt_message="先生の番号を選んでください",
                format_row=lambda idx, row: f"[{idx}] {row['last_name']} {row['first_name']} (ID: {row['user_id']})",
            )
            if sel_inst is not None:
                _run_template_course_search(
                    conn=conn,
                    template_dict=template_dict,
                    normalizer=normalizer,
                    template_key="instructor_to_courses",
                    slots={"USER_ID": sel_inst["user_id"]},
                )

        elif top_choice == "4":
            query_text = input(
                "\n検索したい内容（キーワードや文章）を入力してください: "
            ).strip()
            if not query_text:
                print("検索文字列が空です。")
                continue

            results = normalizer.search_by_natural_language(query_text, k=10)
            if not results:
                print("該当する授業が見つかりませんでした。")
                continue

            print("\n【自然言語による検索結果 (コサイン類似度順)】")
            for idx, res_item in enumerate(results):
                print(
                    f"[{idx}] (類似度: {res_item['score']:.4f}) "
                    f"{res_item['course_id']}: {res_item['title']}"
                )

            raw_s_idx = input(
                "\n気になる授業の番号を選んでください (Enterのみ / -1 で戻る): "
            )
            is_back, s_idx = _parse_back_or_index(raw_s_idx, len(results))
            if is_back:
                continue
            if s_idx is None:
                print("無効な番号です。")
                continue

            selected_item = results[s_idx]
            inspect_course(
                conn,
                template_dict,
                selected_item["course_id"],
                selected_item["title"],
                normalizer,
            )

        elif top_choice == "5":
            query_text = input(
                "\n検索条件を自然言語で入力してください（例：月曜 2限、森田先生など）: "
            ).strip()
            if not query_text:
                print("入力が空です。")
                continue

            courses_res, message = nl_engine.process_query(query_text)

            print(f"\n{message}")
            if courses_res is None or courses_res.empty:
                print("--- トップメニューに戻ります ---")
                continue

            select_course_from_list(conn, template_dict, normalizer, courses_res)

        elif top_choice == "6":
            print(
                "\n🔄 LLMエンジンのリソースを安全に解放し、バックグラウンドワーカーをクリーンアップしています..."
            )
            if "nl_engine" in locals() and nl_engine is not None:
                try:
                    if hasattr(nl_engine, "llm") and hasattr(
                        nl_engine.llm, "llm_engine"
                    ):
                        if hasattr(nl_engine.llm.llm_engine, "shutdown"):
                            nl_engine.llm.llm_engine.shutdown()
                except Exception:
                    pass
                del nl_engine

            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

            print("🧹 残存する vLLM / EngineCore プロセスを掃討中...")
            try:
                subprocess.run(
                    "pkill -9 -f 'VLLM::EngineCore'",
                    shell=True,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    "pkill -9 -f 'vllm'", shell=True, stderr=subprocess.DEVNULL
                )
            except Exception:
                pass

            print("⏳ ハードウェアコンテキストの完全解放を待機中...")
            time.sleep(3.0)

            print("🚀 システムプロセスを再起動します...")
            os.execv(sys.executable, [sys.executable] + sys.argv)

        elif top_choice == "7":
            run_conversational_search_loop(
                conn=conn,
                template_dict=template_dict,
                nl_engine=nl_engine,
                normalizer=normalizer,
            )

        else:
            print("無効な選択です。もう一度入力してください。")


if __name__ == "__main__":
    main()