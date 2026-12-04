import gc
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from nl_search import NaturalLanguageSearchEngine


_SLOT_TOKEN_PATTERN = re.compile(r"'\[([A-Z0-9_]+)\]'|\[([A-Z0-9_]+)\]")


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

        query_vec = self.model.encode(query_text, convert_to_numpy=True).astype(
            np.float32
        )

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
) -> Tuple[Optional[str], float]:
    """
    数字入力を最優先しつつ、日本語や自然言語入力の場合は埋め込みモデルのコサイン類似度で
    メニューの意図をあいまい判定する汎用関数。
    """
    if not user_input:
        return None, 0.0

    raw_norm = unicodedata.normalize("NFKC", user_input).strip()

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
            input_vec = embed_model.encode(raw_norm, convert_to_numpy=True).astype(
                np.float32
            )
            best_key = None
            best_score = -1.0

            for key, label in menu_options.items():
                option_vec = embed_model.encode(label, convert_to_numpy=True).astype(
                    np.float32
                )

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
    """
    授業の属性（1:担当教員, 2:日時, 3:場所, 4:内容）を照会し、結果を表示する。
    戻り値: (正常終了したか, 関連メタデータ)
    """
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
    """
    現在の照会条件（内容または属性）に応じた類似授業を表示し、
    遷移先として選ばれた (course_id, title) を返す。選ばずに戻る場合は None。
    """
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

        try:
            s_selected_idx = int(
                input("\n気になる授業の番号を選んでください (戻る場合は -1): ")
            )
            if s_selected_idx == -1:
                return None
            if s_selected_idx < 0 or s_selected_idx >= len(similar_results):
                print("無効な番号です。")
                return None
            selected_item = similar_results[s_selected_idx]
            return selected_item["course_id"], selected_item["title"]
        except (ValueError, KeyError, IndexError):
            print("無効な番号です。")
            return None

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

    try:
        s_selected_idx = int(
            input("\n気になる授業の番号を選んでください (戻る場合は -1): ")
        )
        if s_selected_idx == -1:
            return None
        if s_selected_idx < 0 or s_selected_idx >= len(similar_res):
            print("無効な番号です。")
            return None
        selected_sim_row = similar_res.loc[s_selected_idx]
        return selected_sim_row["course_id"], selected_sim_row["title"]
    except (ValueError, KeyError, IndexError):
        print("無効な番号です。")
        return None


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
        "-1": "終了（トップに戻る）",
    }
    SUB_MENU = {
        "1": "担当の先生",
        "2": "日時（曜日・時限）",
        "3": "場所（教室）",
        "4": "内容（テーマ・概要）",
        "5": "類似の授業一覧を表示する",
        "-1": "終了（トップに戻る）",
    }

    current_course_id = target_course_id
    current_title = target_title

    while True:
        print(f"\n選択された授業: {current_title} ({current_course_id})")
        print("\n何を知りたいですか？")
        for k, v in INSPECT_MENU.items():
            print(f"  [{k}] {v}")

        raw_input = input("番号を選択してください (数字/日本語入力可): ")
        choice, _ = resolve_menu_choice(raw_input, INSPECT_MENU, normalizer.model)

        if choice == "-1":
            print("\n--- トップメニューに戻ります ---")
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

            raw_sub = input("番号を選択してください (数字/日本語入力可): ")
            sub_choice, _ = resolve_menu_choice(raw_sub, SUB_MENU, normalizer.model)

            if sub_choice == "-1":
                print("\n--- トップメニューに戻ります ---")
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
) -> None:
    if courses_df is None or courses_df.empty:
        print("該当する授業がありません。")
        return

    reset_df = courses_df.reset_index(drop=True)
    print("\n=== 授業一覧 ===")
    for idx, row in reset_df.iterrows():
        print(f"[{idx}] {row['course_id']}: {row['title']}")

    try:
        selected_idx = int(
            input("\n授業の番号を選んでください (戻る場合は -1): ")
        )
        if selected_idx == -1:
            return
        if selected_idx < 0 or selected_idx >= len(reset_df):
            print("無効な番号です。")
            return
        selected_row = reset_df.loc[selected_idx]
        target_course_id = selected_row["course_id"]
        target_title = selected_row["title"]
    except (ValueError, KeyError, IndexError):
        print("無効な番号です。")
        return

    inspect_course(conn, template_dict, target_course_id, target_title, normalizer)


def _select_from_lookup_table(
    conn: sqlite3.Connection,
    sql: str,
    header_title: str,
    empty_message: str,
    prompt_message: str,
    format_row: Callable[[int, pd.Series], str],
) -> Optional[pd.Series]:
    """
    候補一覧のSQLを実行して表示し、ユーザーに番号を選ばせて該当行(Series)を返す。
    キャンセル(-1)や該当なし・不正入力の場合は None を返す。
    """
    df = pd.read_sql(sql, conn)
    if df.empty:
        print(empty_message)
        return None

    reset_df = df.reset_index(drop=True)
    print(f"\n{header_title}")
    for idx, row in reset_df.iterrows():
        print(format_row(int(idx), row))

    try:
        selected_idx = int(input(f"\n{prompt_message} (戻る場合は -1): "))
        if selected_idx == -1:
            return None
        if selected_idx < 0 or selected_idx >= len(reset_df):
            print("無効な番号です。")
            return None
        return reset_df.loc[selected_idx]
    except (ValueError, KeyError, IndexError):
        print("無効な番号です。")
        return None


def _run_template_course_search(
    conn: sqlite3.Connection,
    template_dict: Dict[str, Any],
    normalizer: CourseSimilarityNormalizer,
    template_key: str,
    slots: Dict[str, Any],
) -> None:
    """テンプレートからSQLを生成して実行し、結果を授業一覧選択へ渡す。"""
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
    print("--- 授業情報検索システム (pzasklet 統合版) ---")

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

            try:
                s_idx = int(
                    input("\n気になる授業の番号を選んでください (戻る場合は -1): ")
                )
                if s_idx == -1:
                    continue
                if s_idx < 0 or s_idx >= len(results):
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
            except (ValueError, KeyError, IndexError):
                print("無効な番号です。")
                continue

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

            # 💡 残存するvLLMワーカープロセスを強制終了してデバイスを確実に解放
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

        else:
            print("無効な選択です。もう一度入力してください。")


if __name__ == "__main__":
    main()