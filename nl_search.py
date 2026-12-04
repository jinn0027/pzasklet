from contextlib import contextmanager
import datetime
import difflib
import json
import os
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

_SLOT_TOKEN_PATTERN = re.compile(r"'\[([A-Z0-9_]+)\]'|\[([A-Z0-9_]+)\]")


def build_parameterized_sql(
    sql_template: str,
    slot_values: Dict[str, Any],
) -> Tuple[Optional[str], List[Any], List[str]]:
    """
    テンプレートSQL内の [SLOT] / '[SLOT]' を '?' に変換し、バインド用パラメータリストを返す。
    必須スロットが不足している場合は param_sql を None で返す。
    """
    params: List[Any] = []
    missing_slots: List[str] = []

    def _replace_match(match: re.Match) -> str:
        slot_name = match.group(1) or match.group(2)
        if not slot_name:
            return match.group(0)

        if slot_name == "USER_ID" and "USER_ID" not in slot_values:
            val = slot_values.get("INSTRUCTOR_NAME")
        else:
            val = slot_values.get(slot_name)

        if val is None or str(val).strip() == "":
            missing_slots.append(slot_name)
            return match.group(0)

        params.append(val)
        return "?"

    param_sql = _SLOT_TOKEN_PATTERN.sub(_replace_match, sql_template)

    if missing_slots:
        return None, [], missing_slots

    return param_sql, params, []


class _StepTimer:
    """処理ステップごとの経過時間（ミリ秒）を記録するタイマー。"""

    def __init__(self) -> None:
        self.timings_ms: Dict[str, float] = {}
        self._total_start = time.perf_counter()

    @contextmanager
    def measure(self, step_name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.timings_ms[step_name] = (
                self.timings_ms.get(step_name, 0.0) + elapsed_ms
            )

    def total_ms(self) -> float:
        return (time.perf_counter() - self._total_start) * 1000.0

    def format_summary(self) -> str:
        parts = [f"{k}={v:.1f}ms" for k, v in self.timings_ms.items()]
        parts.append(f"total={self.total_ms():.1f}ms")
        return " | ".join(parts)


@dataclass
class _EntityCache:
    """DBから読み込んだマスタ候補と正規化済みルックアップ構造のキャッシュ。"""

    instructor_exact_to_uid: Dict[str, str]
    instructor_entries: List[Tuple[str, str]]  # (normalized_label, uid)
    instructor_hints: List[str]

    slot_exact_maps: Dict[str, Dict[str, str]]
    slot_candidates: Dict[str, List[str]]
    slot_hints: Dict[str, List[str]]


class NaturalLanguageSearchEngine:
    TARGET_MAPPING: Dict[str, Tuple[str, str]] = {
        "DAY_OF_WEEK": ("Course_Schedule", "day_of_week"),
        "PERIOD": ("Course_Schedule", "period"),
        "ROOM_ID": ("Room", "room_id"),
        "FORMAT": ("Course", "format"),
        "FACULTY": ("Course", "faculty"),
    }

    SYNONYM_MAP: Dict[str, str] = {
        "instructor": "INSTRUCTOR_NAME",
        "teacher": "INSTRUCTOR_NAME",
        "professor": "INSTRUCTOR_NAME",
        "name": "INSTRUCTOR_NAME",
        "day": "DAY_OF_WEEK",
        "week": "DAY_OF_WEEK",
        "period": "PERIOD",
        "time": "PERIOD",
        "room": "ROOM_ID",
        "location": "ROOM_ID",
        "place": "ROOM_ID",
        "credit": "CREDITS",
        "credits": "CREDITS",
        "format": "FORMAT",
        "eval": "EVAL_ITEM",
        "evaluation": "EVAL_ITEM",
        "faculty": "FACULTY",
        "department": "FACULTY",
    }

    def __init__(
        self,
        conn: sqlite3.Connection,
        templates: Union[str, List[Dict[str, Any]], Dict[str, Any]] = None,
        template_dict: Union[List[Dict[str, Any]], Dict[str, Any]] = None,
        model_path: str = "/opt/models/Qwen/Qwen3-4B-Instruct-2507",
        embed_model_path: str = "/opt/models/pkshatech/GLuCoSE-base-ja-v2",
        log_file: str = "failed_queries.jsonl",
        device: Optional[str] = None,
        **kwargs: Any,
    ):
        self.conn = conn
        self.log_file = log_file
        self.device = device

        target = templates if templates is not None else template_dict
        if target is None:
            raise ValueError("テンプレートを指定してください。")

        # テンプレートおよびスロット定義のロード
        self.template_dict, self.slots_definition = self._load_templates_and_metadata(
            target
        )

        print(f"[DEBUG] ロードされたスロット定義: {list(self.slots_definition.keys())}")
        print(f"[DEBUG] ロードされたテンプレート数: {len(self.template_dict)}")

        # DBマスタ候補のメモリキャッシュを構築
        self._entity_cache: _EntityCache = self._build_entity_cache()

        # 1. LLMの初期化
        print(f"🔄 自然言語検索エンジン用 LLMをロード中... (モデル: {model_path})")
        self.llm, self.sampling_params = self._init_vllm(model_path)

        # 2. テンプレート埋め込みモデルの初期化 & ベクトル事前生成
        print(
            f"🔄 テンプレート埋め込みモデルをロード中... (モデル: {embed_model_path})"
        )
        self.embed_model = self._init_embed_model(embed_model_path)
        self.template_embeddings = self._build_template_embeddings()

        print("✅ 自然言語検索エンジンの準備完了")

    @staticmethod
    def _norm_key(text: Any) -> str:
        if text is None:
            return ""
        return unicodedata.normalize("NFKC", str(text)).strip().lower()

    def _build_entity_cache(self) -> _EntityCache:
        """起動時にDBから候補一覧を読み込み、高速検索・ヒント生成用のキャッシュを構築する。"""
        instructor_exact_to_uid: Dict[str, str] = {}
        instructor_entries: List[Tuple[str, str]] = []
        instructor_hints: List[str] = []

        try:
            user_df = pd.read_sql(
                "SELECT DISTINCT user_id, last_name, first_name FROM User",
                self.conn,
            )
            seen_hints = set()
            for _, row in user_df.iterrows():
                uid = (
                    str(row["user_id"]).strip()
                    if row["user_id"] is not None
                    else ""
                )
                if not uid:
                    continue
                lname = (
                    str(row["last_name"]).strip()
                    if row["last_name"] is not None
                    else ""
                )
                fname = (
                    str(row["first_name"]).strip()
                    if row["first_name"] is not None
                    else ""
                )
                full_name = f"{lname}{fname}".strip()

                hint_label = f"{lname} ({uid})" if lname else uid
                if hint_label not in seen_hints and len(instructor_hints) < 15:
                    seen_hints.add(hint_label)
                    instructor_hints.append(hint_label)

                for raw_candidate in [uid, lname, fname, full_name]:
                    norm_c = self._norm_key(raw_candidate)
                    if norm_c:
                        instructor_exact_to_uid.setdefault(norm_c, uid)
                        instructor_entries.append((norm_c, uid))
        except Exception as db_err:
            print(f"[警告] 教員キャッシュの構築に失敗しました: {db_err}")

        slot_exact_maps: Dict[str, Dict[str, str]] = {}
        slot_candidates: Dict[str, List[str]] = {}
        slot_hints: Dict[str, List[str]] = {}

        for slot_upper, (table_name, col_name) in self.TARGET_MAPPING.items():
            exact_map: Dict[str, str] = {}
            candidates: List[str] = []
            try:
                df = pd.read_sql(
                    f"SELECT DISTINCT {col_name} FROM {table_name}", self.conn
                )
                for raw_val in df[col_name].dropna().tolist():
                    s_val = str(raw_val).strip()
                    if not s_val:
                        continue
                    candidates.append(s_val)
                    norm_v = self._norm_key(s_val)
                    if norm_v:
                        exact_map.setdefault(norm_v, s_val)
            except Exception as db_err:
                print(
                    f"[警告] スロット '{slot_upper}' キャッシュの構築に失敗しました: {db_err}"
                )

            slot_exact_maps[slot_upper] = exact_map
            slot_candidates[slot_upper] = candidates
            slot_hints[slot_upper] = candidates[:15]

        return _EntityCache(
            instructor_exact_to_uid=instructor_exact_to_uid,
            instructor_entries=instructor_entries,
            instructor_hints=instructor_hints,
            slot_exact_maps=slot_exact_maps,
            slot_candidates=slot_candidates,
            slot_hints=slot_hints,
        )

    def refresh_entity_cache(self) -> None:
        """DBの内容更新後にエンティティキャッシュを再構築する。"""
        self._entity_cache = self._build_entity_cache()

    def _load_templates_and_metadata(
        self, templates: Union[str, List[Dict[str, Any]], Dict[str, Any]]
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        raw_data = templates
        if isinstance(templates, str):
            if not os.path.exists(templates):
                raise FileNotFoundError(
                    f"テンプレートファイルが見つかりません: {templates}"
                )
            with open(templates, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

        slots_def: Dict[str, str] = {}
        templates_body: Dict[str, Dict[str, Any]] = {}

        if isinstance(raw_data, dict):
            slots_def = raw_data.get("slots", {})
            body_source = raw_data.get("templates", raw_data)
            if isinstance(body_source, dict):
                templates_body = {
                    k: v for k, v in body_source.items() if k not in ["slots"]
                }
            elif isinstance(body_source, list):
                templates_body = {
                    t["id"]: t for t in body_source if isinstance(t, dict) and "id" in t
                }
        elif isinstance(raw_data, list):
            templates_body = {
                t["id"]: t for t in raw_data if isinstance(t, dict) and "id" in t
            }

        if not slots_def:
            extracted_slots = set()
            for t_info in templates_body.values():
                q = t_info.get("question", "")
                sql = t_info.get("sql", "")
                found = re.findall(r"\[([A-Z0-9_]+)\]", f"{q} {sql}")
                for f in found:
                    if f != "USER_ID":
                        extracted_slots.add(f)
            slots_def = {s: f"Automatic slot for {s}" for s in extracted_slots}

        return templates_body, slots_def

    def _init_vllm(self, model_path: str):
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            max_model_len=4096,
        )
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=128,
            seed=42,
            repetition_penalty=1.1,
        )
        return llm, sampling_params

    def _init_embed_model(self, model_path: str):
        load_kwargs: Dict[str, Any] = {}
        if self.device:
            load_kwargs["device"] = self.device
        try:
            return SentenceTransformer(model_path, **load_kwargs)
        except Exception:
            return SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2", **load_kwargs
            )

    def _build_template_embeddings(self) -> Dict[str, np.ndarray]:
        embeddings_dict: Dict[str, np.ndarray] = {}
        for t_id, t_info in self.template_dict.items():
            q_text = t_info.get("question", "")
            vec = self.embed_model.encode(
                q_text, convert_to_numpy=True, show_progress_bar=False
            )
            embeddings_dict[t_id] = vec.astype(np.float32)
        return embeddings_dict

    @staticmethod
    def _calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def _log_failed_query(self, user_query: str, reason: str) -> None:
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "query": user_query,
            "reason": reason,
        }
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[警告] 失敗ログの書き込みに失敗しました: {e}")

    def _parse_query_with_llm(self, user_query: str) -> Dict[str, Any]:
        desc_lines: List[str] = []
        default_json_dict: Dict[str, Any] = {}
        cache = self._entity_cache

        for slot, description in self.slots_definition.items():
            key_name = slot.lower()
            default_json_dict[key_name] = None

            slot_upper = slot.upper()
            hint_str = ""
            if slot_upper == "INSTRUCTOR_NAME" and cache.instructor_hints:
                hint_str = f" [登録例: {', '.join(cache.instructor_hints)}]"
            elif slot_upper in cache.slot_hints and cache.slot_hints[slot_upper]:
                hint_str = f" [選択肢例: {', '.join(cache.slot_hints[slot_upper])}]"

            desc_lines.append(f"- {key_name}: {description}{hint_str}")

        json_format_str = json.dumps(default_json_dict, ensure_ascii=False, indent=2)

        prompt = (
            "あなたは大学の授業検索システムのクエリパーサーです。\n"
            "ユーザーの質問から検索条件を分析し、以下のJSON形式で抽出してください。\n\n"
            "【抽出ルール】\n"
            "1. 下記の【スロット定義】にあるキー名（小文字のキー）をそのままJSONのキーとして使用してください。新しいキーを追加しないでください。\n"
            "2. 質問文に含まれる値（人名や条件）をそのままの文字列で切り出してください。\n"
            "3. 質問文に該当する条件がないスロットは、すべて `null` にしてください。\n"
            "4. 「string」などのプレースホルダーや説明文は絶対に出力せず、純粋なJSONオブジェクトのみを出力してください。\n\n"
            "【スロット定義】\n"
            + "\n".join(desc_lines)
            + "\n\n"
            f"ユーザーの質問: {user_query}\n\n"
            "出力JSONフォーマット:\n"
            f"{json_format_str}"
        )

        try:
            outputs = self.llm.generate([prompt], self.sampling_params)
            raw_output = outputs[0].outputs[0].text.strip()
            print(f"\n[DEBUG] LLMの出力:\n{raw_output}")

            json_str = None
            code_block_match = re.search(
                r"```(?:json)?\s*(\{.*?\})\s*```", raw_output, re.DOTALL
            )
            if code_block_match:
                json_str = code_block_match.group(1)
            else:
                start_idx = raw_output.find("{")
                if start_idx != -1:
                    depth = 0
                    in_string = False
                    escape = False
                    end_idx = -1
                    for i in range(start_idx, len(raw_output)):
                        char = raw_output[i]
                        if escape:
                            escape = False
                            continue
                        if char == "\\" and in_string:
                            escape = True
                            continue
                        if char == '"':
                            in_string = not in_string
                            continue
                        if not in_string:
                            if char == "{":
                                depth += 1
                            elif char == "}":
                                depth -= 1
                                if depth == 0:
                                    end_idx = i
                                    break
                    if end_idx != -1:
                        json_str = raw_output[start_idx : end_idx + 1]

            if json_str:
                parsed = json.loads(json_str)
                return parsed if isinstance(parsed, dict) else {}

            return {}
        except Exception as e:
            print(f"[警告] LLMによるクエリ解析エラー: {e}")
            return {}

    @staticmethod
    def _is_safe_substring_match(norm_query: str, norm_cand: str) -> bool:
        """短い文字列による誤爆を防ぐガード付き部分一致判定。"""
        if not norm_query or not norm_cand:
            return False
        min_len = 3 if norm_cand.isascii() and norm_cand.isalnum() else 2
        if len(norm_cand) < min_len or len(norm_query) < min_len:
            return False
        return (norm_cand in norm_query) or (norm_query in norm_cand)

    def _resolve_entity(self, slot_name: str, value: Any) -> Any:
        """キャッシュ済みのDB候補を使い、段階的に安全度を高めながらエンティティを解決する。"""
        if value is None:
            return None

        val_str = str(value).strip()
        if not val_str or val_str.lower() == "string":
            return None

        norm_val = self._norm_key(val_str)
        slot_upper = slot_name.upper()
        cache = self._entity_cache

        if slot_upper == "INSTRUCTOR_NAME":
            # 1. 完全一致
            if norm_val in cache.instructor_exact_to_uid:
                return cache.instructor_exact_to_uid[norm_val]

            # 2. 長さガード付き部分一致（一意に定まる場合のみ採用）
            partial_uids = {
                uid
                for norm_c, uid in cache.instructor_entries
                if self._is_safe_substring_match(norm_val, norm_c)
            }
            if len(partial_uids) == 1:
                return next(iter(partial_uids))

            # 3. 厳しめの閾値（0.7）でのあいまい一致
            norm_labels = [norm_c for norm_c, _ in cache.instructor_entries]
            close_matches = difflib.get_close_matches(
                norm_val, norm_labels, n=1, cutoff=0.7
            )
            if close_matches:
                matched = cache.instructor_exact_to_uid.get(close_matches[0])
                if matched:
                    return matched

            return val_str

        if slot_upper in self.TARGET_MAPPING:
            exact_map = cache.slot_exact_maps.get(slot_upper, {})
            candidates = cache.slot_candidates.get(slot_upper, [])

            # 1. 完全一致
            if norm_val in exact_map:
                return exact_map[norm_val]

            # 2. 長さガード付き部分一致（一意に定まる場合のみ採用）
            partial_hits = [
                c
                for c in candidates
                if self._is_safe_substring_match(norm_val, self._norm_key(c))
            ]
            unique_partials = list(dict.fromkeys(partial_hits))
            if len(unique_partials) == 1:
                return unique_partials[0]

            # 3. 厳しめの閾値（0.7）でのあいまい一致
            norm_cand_map = {
                self._norm_key(c): c for c in candidates if self._norm_key(c)
            }
            close_matches = difflib.get_close_matches(
                norm_val, list(norm_cand_map.keys()), n=1, cutoff=0.7
            )
            if close_matches:
                return norm_cand_map[close_matches[0]]

        return value

    @staticmethod
    def _normalize_with_spans(text: str) -> Tuple[str, List[Tuple[int, int]]]:
        """
        NFKC正規化＋小文字化を行った文字列と、各文字が元textのどの (start, end) 範囲に
        対応するかのスパンリストを返す。
        """
        norm_chars: List[str] = []
        spans: List[Tuple[int, int]] = []

        i = 0
        n = len(text)
        while i < n:
            j = i + 1
            while j < n and unicodedata.category(text[j]).startswith("M"):
                j += 1
            chunk = text[i:j]
            norm_chunk = unicodedata.normalize("NFKC", chunk).lower()
            for ch in norm_chunk:
                norm_chars.append(ch)
                spans.append((i, j))
            i = j

        return "".join(norm_chars), spans

    def _mask_query_safely(
        self, user_query: str, parsed_conds: Dict[str, Any]
    ) -> str:
        """NFKC正規化後の位置ズレを起こさずに、抽出値に対応する箇所を [SLOT] に置換する。"""
        masked_query = str(user_query)

        for slot in self.slots_definition.keys():
            slot_upper = slot.upper()
            raw_val = parsed_conds.get(slot.lower())
            if raw_val is None:
                continue

            str_raw_val = str(raw_val).strip()
            if not str_raw_val or str_raw_val.lower() == "string":
                continue

            norm_query, spans = self._normalize_with_spans(masked_query)
            norm_target, _ = self._normalize_with_spans(str_raw_val)
            if not norm_target:
                continue

            match_idx = norm_query.find(norm_target)
            if match_idx == -1:
                continue

            end_norm_idx = match_idx + len(norm_target) - 1
            if 0 <= match_idx < len(spans) and 0 <= end_norm_idx < len(spans):
                orig_start = spans[match_idx][0]
                orig_end = spans[end_norm_idx][1]
                masked_query = (
                    masked_query[:orig_start]
                    + f"[{slot_upper}]"
                    + masked_query[orig_end:]
                )

        return masked_query

    def process_query(self, user_query: str) -> Tuple[Optional[pd.DataFrame], str]:
        timer = _StepTimer()
        try:
            # 1. LLMによる条件抽出
            with timer.measure("llm_parse"):
                parsed_conds = self._parse_query_with_llm(user_query)
            print(f"\n[DEBUG] LLM抽出された生データ: {parsed_conds}")

            with timer.measure("entity_resolution"):
                slot_values: Dict[str, Any] = {}
                for slot in self.slots_definition.keys():
                    slot_upper = slot.upper()
                    val = None

                    for k, v in parsed_conds.items():
                        if v is not None and str(v).lower() == "string":
                            continue

                        k_lower = k.lower()
                        k_upper = k.upper()

                        if k_upper == slot_upper:
                            val = v
                            break

                        mapped_slot = self.SYNONYM_MAP.get(k_lower)
                        if mapped_slot and mapped_slot.upper() == slot_upper:
                            val = v
                            break

                        if k_lower in slot.lower() or slot.lower() in k_lower:
                            val = v
                            break

                    resolved_val = self._resolve_entity(slot, val)
                    slot_values[slot] = resolved_val

            print(f"[DEBUG] マッピング・解決されたスロット値: {slot_values}")

            # 2. クエリの匿名化（スパン対応付きNFKC正規化で安全に置換）
            with timer.measure("mask_query"):
                masked_query = self._mask_query_safely(user_query, parsed_conds)
            print(f"[DEBUG] 匿名化されたクエリ: {masked_query}")

            # 3. マスク済みクエリのベクトル化
            with timer.measure("embed_query"):
                query_vec = self.embed_model.encode(
                    masked_query, convert_to_numpy=True
                ).astype(np.float32)

            # 4. 全テンプレートとのコサイン類似度計算
            with timer.measure("template_matching"):
                similarities = []
                for t_id, t_info in self.template_dict.items():
                    t_vec = self.template_embeddings[t_id]
                    score = self._calculate_cosine_similarity(query_vec, t_vec)
                    similarities.append(
                        {
                            "id": t_id,
                            "question": t_info.get("question"),
                            "sql": t_info.get("sql"),
                            "score": score,
                        }
                    )

                similarities.sort(key=lambda x: x["score"], reverse=True)

            print("\n[DEBUG] テンプレート類似度マッチング上位候補:")
            for rank, item in enumerate(similarities[:3]):
                print(
                    f"  [{rank+1}] スコア: {item['score']:.4f} | "
                    f"テンプレート文: {item['question']} (id: {item['id']})"
                )

            if not similarities or similarities[0]["score"] < 0.3:
                reason = "No suitable template matched via embedding similarity."
                self._log_failed_query(user_query, reason)
                print(f"[TIMING] {timer.format_summary()}")
                return (
                    None,
                    "申し訳ありません。入力された条件から授業を特定できませんでした。「月曜 2限」や先生の名前を指定して再度お試しください。",
                )

            # 5. 上位候補を順に試行（SQL内のプレースホルダーを基準に充填・バインド）
            df = None
            filled_sql_debug = ""
            selected_template = None

            with timer.measure("sql_execution"):
                for candidate in similarities[:3]:
                    if candidate["score"] < 0.2:
                        break

                    temp_sql = candidate.get("sql") or ""
                    param_sql, params, missing_slots = build_parameterized_sql(
                        temp_sql, slot_values
                    )

                    if param_sql is None or missing_slots:
                        print(
                            f"[DEBUG] テンプレート {candidate['id']} は必要なスロット値が不足しているためスキップします "
                            f"(不足: {', '.join(missing_slots)})。"
                        )
                        continue

                    if re.search(r"\[[A-Z0-9_]+\]", param_sql):
                        print(
                            f"[DEBUG] テンプレート {candidate['id']} に未解決のプレースホルダーが残っているためスキップします。"
                        )
                        continue

                    print(
                        f"\n[DEBUG] 試行中のテンプレート: {candidate['id']} (スコア: {candidate['score']:.4f})"
                    )
                    print(f"[DEBUG] 生成SQL:\n{param_sql} | params={params}")

                    try:
                        temp_df = pd.read_sql(param_sql, self.conn, params=params)
                        print(f"[DEBUG] 実行結果件数: {len(temp_df)} 件")
                        df = temp_df
                        filled_sql_debug = f"{param_sql} | params={params}"
                        selected_template = candidate
                        break
                    except Exception as sql_err:
                        print(f"[DEBUG] SQL実行エラー: {sql_err}")
                        continue

            print(f"[TIMING] {timer.format_summary()}")

            if selected_template is None or df is None:
                reason = "All top matching templates failed to execute or yield results."
                self._log_failed_query(user_query, reason)
                return None, "該当する条件の授業は見つかりませんでした。"

            print(
                f"\n[DEBUG] 最終採用テンプレート: {selected_template['id']} (スコア: {selected_template['score']:.4f})"
            )
            print(f"[DEBUG] 実行SQL:\n{filled_sql_debug}")

            if df.empty:
                reason = (
                    f"Query executed successfully but returned 0 results. SQL: {filled_sql_debug}"
                )
                self._log_failed_query(user_query, reason)
                return None, "該当する条件の授業は見つかりませんでした。"

            print("\n【検索結果（詳細）】")
            print(df.to_string(index=False))

            return df, "以下の授業が見つかりました。次のアクションを選択してください："

        except Exception as e:
            error_reason = f"Exception occurred: {str(e)}"
            self._log_failed_query(user_query, error_reason)
            print(f"[TIMING] {timer.format_summary()}")
            print(f"[エラー] クエリ処理中に例外が発生しました: {e}")
            return None, "処理中にエラーが発生しました。別の言い方で試してみてください。"