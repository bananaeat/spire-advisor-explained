"""Spire Advisor Explained — Local Interpretability Engine for SpireAdvisor.

Provides real-time, zero-gameplay-latency explainability for SpireNet v2.x models:
  - 51-bin HL-Gauss distributional value analysis (histogram, E[V], std, P10/P50/P90,
    risk / bimodality classification, P(Win)).
  - Exact Batched Entity Leave-One-Out (LOO) causal attribution over Relics, Potions,
    Enemies, Hand cards, per-copy Deck cards, Act Boss, and in-distribution future Map nodes.
  - Exact per-option post-choice P(Win) simulation for Card Reward, Shop, Rest Site,
    Card Removal / Upgrade, and Reward screens.
  - White-box residual module ablation over SpireNet's zero-initialized domain modules.
  - Exact Add-One-In Wishlist (top cards & relics that boost P(Win) the most), cached by deck/relics.
  - Lean local JSON API on 127.0.0.1:47801 serving the native in-game Godot HUD.
"""
from __future__ import annotations

import collections
import http.server
import json
import logging
import math
import os
import re
import socketserver
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from spire.proto import Frame
from spire.schema import (
    ActionCol,
    CardCol,
    CardSelectSub,
    CreatureCol,
    CreatureKind,
    G,
    IntentCol,
    ItemZone,
    Kind,
    MapNodeCol,
    MapNodeState,
    OptionCol,
    OptionKind,
    OrbCol,
    PotionCol,
    PowerCol,
    RelicCol,
    SeatCol,
    Table,
    Verb,
    Zone,
)
from spire.tokenize import Ent, Sample, batch_to

log = logging.getLogger("spire_xai")

DEFAULT_XAI_HOST = "127.0.0.1"
DEFAULT_XAI_PORT = 47801
MAX_HISTORY = 30
MAX_LOO_GROUPS = 24

_DEFAULT_SETTINGS: dict[str, bool] = {
    "combat_compute": True,
    "enable_wishlist": True,
    "enable_option_pwin": True,
    "enable_module_ablation": True,
    "show_value_dist": True,
    "pause_when_hidden": True,
}

_KIND_ZH: dict[int, str] = {
    int(Kind.MAP): "地图路线",
    int(Kind.COMBAT): "战斗",
    int(Kind.CARD_SELECT): "选牌操作",
    int(Kind.REWARD): "战利品",
    int(Kind.CARD_REWARD): "选牌奖励",
    int(Kind.EVENT): "事件",
    int(Kind.SHOP): "商店",
    int(Kind.REST): "火堆",
    int(Kind.TREASURE): "宝箱",
    int(Kind.CONFIRM): "确认",
    int(Kind.BUNDLE): "组合包",
    int(Kind.CRYSTAL): "水晶球",
}

_CHAR_ZH: dict[str, str] = {
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
    "FOOL": "愚者",
}

_MODULE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("macro_obs_v1", "宏观决策模块 (macro_obs_v1)", "火堆收益、选牌协同、16步地图DP、商店预算与事件语义"),
    ("combat_tactical_v2", "战斗战术 v2 (combat_tactical_v2)", "X费牌、双倍遗物、双Boss留药与回合末自杀预警"),
    ("pile_forecast_v1", "抽牌堆预测 (pile_forecast_v1)", "抽牌堆超几何分布与鬼抽风险预测"),
    ("tactical_mech", "战术与路线 DP (tactical_mech)", "全额伤害预期、状态标签与基础地图路径规划"),
    ("relic_mech", "遗物机制编码 (relic_mech)", "遗物触发阈值与计数器精确分桶"),
    ("class_mech", "职业核心机制 (class_mech)", "充能球、毒/弃牌、星辰、奥斯蒂/厄运等职业机制"),
    ("class_deck_mech", "卡组协同机制 (class_deck_mech)", "跨牌堆的职业卡组构筑协同特征"),
    ("fool_mech", "愚者专属机制 (fool_mech)", "箭矢与旋律体系状态特征"),
    ("defect_detail_v1", "1207 机器人专精 (defect_detail_v1)", "充能球槽/回合末被动斩杀/计数遗物与特定Boss对策"),
    ("ironclad_control_v2", "1207 铁甲专精 v2 (ironclad_control_v2)", "消耗/力量/烧血与高难Boss控制信号"),
    ("silent_control_v2", "1207 猎手专精 v2 (silent_control_v2)", "中毒上限/无实体修正/弃牌与特定Boss控制信号"),
    ("regent_control_v2", "1207 储君专精 v2 (regent_control_v2)", "星辰/锻造节奏与高难Boss控制信号"),
    ("necro_control_v2", "1207 亡灵专精 v2 (necro_control_v2)", "奥斯蒂/厄运斩杀与多段Boss同步控制"),
    ("fool_control_v1", "1207 愚者专精 (fool_control_v1)", "愚者箭矢/旋律与高难Boss控制信号"),
    ("orb_control_v1", "恐惧充能球控制 (orb_control_v1)", "恐惧模式充能球与节奏控制"),
)


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


class LocLookup:
    """Fast localized title lookup: prefers live game export (SPIRE_XAI_LOC_CACHE), falls back to vocab_dir."""

    def __init__(self, vocab_dir: Path | None) -> None:
        self._primary: dict[str, dict[str, str]] = {}
        self._fallback: dict[str, dict[str, str]] = {}
        self._vocab_dir = vocab_dir
        self._cache_path: Path | None = self._resolve_loc_cache_path()
        self._cache_mtime: float = -1.0
        self._load_vocab_fallback()
        self._maybe_reload_cache()

    @staticmethod
    def _resolve_loc_cache_path() -> Path | None:
        env = os.environ.get("SPIRE_XAI_LOC_CACHE", "").strip()
        if env:
            return Path(env)
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "SpireAdvisorExplained" / "loc_cache.json"
        return Path.home() / ".spireadvisor_explained" / "loc_cache.json"

    def _load_vocab_fallback(self) -> None:
        if self._vocab_dir is None:
            return
        for fname, target in (
            ("fair-localization-zhs.json", self._primary),
            ("fair-localization-eng.json", self._fallback),
        ):
            p = self._vocab_dir / fname
            if p.is_file():
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    tables = raw.get("tables", {})
                    if isinstance(tables, dict):
                        target.update(tables)
                except Exception as e:
                    log.warning("xai_mod: failed to load %s: %s", p, e)

    def _maybe_reload_cache(self) -> None:
        p = self._cache_path
        if p is None or not p.is_file():
            return
        try:
            mt = p.stat().st_mtime
            if mt == self._cache_mtime:
                return
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                tables = raw.get("tables")
                if isinstance(tables, dict):
                    self._primary.update(tables)
                fb = raw.get("fallback")
                if isinstance(fb, dict):
                    self._fallback.update(fb)
            self._cache_mtime = mt
        except Exception as e:
            log.debug("xai_mod: failed to load live loc cache %s: %s", p, e)

    def title(self, table_name: str, key: str) -> str:
        if not key or key in ("<PAD>", "<UNK>"):
            return key or "?"
        self._maybe_reload_cache()
        clean_key = key.split(":", 1)[1] if ":" in key else key
        for tables in (self._primary, self._fallback):
            tbl = tables.get(table_name)
            if not tbl:
                continue
            for suffix in (".title", ".name"):
                t = tbl.get(f"{clean_key}{suffix}")
                if isinstance(t, str) and t.strip():
                    s = t.strip()
                    s = s.replace("#C{Count}", "").replace("{Relic}", "遗物").replace("{Gold}", "").replace("{Potion}", "药水")
                    if "{" in s and "}" in s:
                        s = re.sub(r"\{[^}]+\}", "", s)
                    return s.strip() or _prettify_id(clean_key)
        return _prettify_id(clean_key)


def _prettify_id(raw: str) -> str:
    s = raw.strip()
    if ":" in s:
        s = s.split(":", 1)[1]
    s = s.replace("_", " ").strip()
    return s.title() if s.isupper() else s


def _vocab_name(vocab: Any, cat: str, idx: int) -> str:
    try:
        return str(vocab.name(cat, int(idx)))
    except Exception:
        return f"#{idx}"


def _format_card_name(vocab: Any, loc: LocLookup, card_id: int, upg: int = 0) -> str:
    raw = _vocab_name(vocab, "card", card_id)
    title = loc.title("cards", raw)
    if upg == 1:
        return f"{title}+"
    if upg > 1:
        return f"{title}+{upg}"
    return title


def _format_relic_name(vocab: Any, loc: LocLookup, relic_id: int) -> str:
    raw = _vocab_name(vocab, "relic", relic_id)
    return loc.title("relics", raw)


def _format_potion_name(vocab: Any, loc: LocLookup, potion_id: int) -> str:
    raw = _vocab_name(vocab, "potion", potion_id)
    return loc.title("potions", raw)


def _format_monster_name(vocab: Any, loc: LocLookup, model_id: int) -> str:
    raw = _vocab_name(vocab, "monster", model_id)
    return loc.title("monsters", raw)


def _format_orb_name(vocab: Any, loc: LocLookup, orb_id: int) -> str:
    raw = _vocab_name(vocab, "orb", orb_id)
    return loc.title("orbs", raw)


def _format_encounter_name(vocab: Any, loc: LocLookup, enc_id: int) -> str:
    if enc_id <= 1:
        return ""
    raw = _vocab_name(vocab, "encounter", enc_id)
    t = loc.title("encounters", raw)
    return t


def _decode_action_label(frame: Frame, vocab: Any, loc: LocLookup, row: int) -> str:
    actions_tbl = frame.tables[int(Table.ACTIONS)]
    if actions_tbl is None or row < 0 or row >= actions_tbl.shape[0]:
        return f"动作 #{row}"
    ar = actions_tbl[row]
    verb = int(ar[int(ActionCol.VERB)])
    src_t = int(ar[int(ActionCol.SRC_TABLE)])
    src_r = int(ar[int(ActionCol.SRC_ROW)])
    tgt_r = int(ar[int(ActionCol.TGT_ROW)])

    tgt_str = ""
    if tgt_r >= 0:
        creatures = frame.tables[int(Table.CREATURES)]
        if creatures is not None and tgt_r < creatures.shape[0]:
            m_id = int(creatures[tgt_r, int(CreatureCol.MODEL_ID)])
            hp = int(creatures[tgt_r, int(CreatureCol.HP)])
            tgt_str = f" → {_format_monster_name(vocab, loc, m_id)} ({hp}HP)"

    if verb == int(Verb.END_TURN):
        return "结束回合"
    if verb == int(Verb.SKIP):
        return "跳过"
    if verb == int(Verb.PROCEED):
        return "继续前进"
    if verb == int(Verb.CONFIRM_SELECTION):
        return "确认选择"
    if verb == int(Verb.CANCEL):
        return "取消"
    if verb == int(Verb.OPEN_CHEST):
        return "打开宝箱"
    if verb == int(Verb.UNDO_END_TURN):
        return "撤销结束回合"

    if verb in (int(Verb.PLAY_CARD), int(Verb.PICK_OFFER_CARD), int(Verb.SELECT_CARD)):
        cards = frame.tables[int(Table.CARDS)]
        prefix = {
            int(Verb.PLAY_CARD): "打出",
            int(Verb.PICK_OFFER_CARD): "抓取",
            int(Verb.SELECT_CARD): "选择",
        }[verb]
        if cards is not None and src_t == int(Table.CARDS) and 0 <= src_r < cards.shape[0]:
            cid = int(cards[src_r, int(CardCol.CARD_ID)])
            upg = int(cards[src_r, int(CardCol.UPGRADE_LEVEL)])
            cost = int(cards[src_r, int(CardCol.ENERGY_COST)])
            cname = _format_card_name(vocab, loc, cid, upg)
            cost_s = f"[{cost}费] " if verb == int(Verb.PLAY_CARD) and cost >= 0 else ""
            return f"{prefix} {cost_s}{cname}{tgt_str}"
        return f"{prefix} #{src_r}{tgt_str}"

    if verb in (int(Verb.USE_POTION), int(Verb.DISCARD_POTION)):
        pots = frame.tables[int(Table.POTIONS)]
        prefix = "喝" if verb == int(Verb.USE_POTION) else "丢弃"
        if pots is not None and src_t == int(Table.POTIONS) and 0 <= src_r < pots.shape[0]:
            pid = int(pots[src_r, int(PotionCol.POTION_ID)])
            return f"{prefix} {_format_potion_name(vocab, loc, pid)}{tgt_str}"
        return f"{prefix} 药水#{src_r}{tgt_str}"

    if verb == int(Verb.TRAVEL):
        nodes = frame.tables[int(Table.MAP_NODES)]
        if nodes is not None and src_t == int(Table.MAP_NODES) and 0 <= src_r < nodes.shape[0]:
            r_idx = int(nodes[src_r, int(MapNodeCol.ROW)])
            c_idx = int(nodes[src_r, int(MapNodeCol.COL)])
            pt = int(nodes[src_r, int(MapNodeCol.POINT_TYPE)])
            pt_raw = _vocab_name(vocab, "enum:MapPointType", pt)
            pt_key = pt_raw.split(":", 1)[-1].replace("_", "").replace(" ", "").lower()
            pt_zh = {
                "monster": "普通怪",
                "elite": "精英",
                "restsite": "火堆",
                "shop": "商店",
                "treasure": "宝箱",
                "unknown": "问号(?)",
                "unassigned": "未知节点",
                "boss": "Boss",
                "ancient": "古神事件",
            }.get(pt_key, _prettify_id(pt_raw))
            return f"前往 {pt_zh} (行{r_idx + 1}, 列{c_idx + 1})"
        return f"前往节点 #{src_r}"

    if verb == int(Verb.CHOOSE_OPTION):
        opts = frame.tables[int(Table.OPTIONS)]
        if opts is not None and src_t == int(Table.OPTIONS) and 0 <= src_r < opts.shape[0]:
            okind = int(opts[src_r, int(OptionCol.KIND)])
            key_id = int(opts[src_r, int(OptionCol.KEY_ID)])
            price = int(opts[src_r, int(OptionCol.PRICE)])
            ref_t = int(opts[src_r, int(OptionCol.REF_TABLE)])
            ref_r = int(opts[src_r, int(OptionCol.REF_ROW)])
            ref_label = _decode_ref_entity(frame, vocab, loc, ref_t, ref_r)
            price_s = f" ({price}G)" if price > 0 else ""

            if okind == int(OptionKind.SHOP_ENTRY):
                if ref_label:
                    return f"购买 {ref_label}{price_s}"
                key_name = _vocab_name(vocab, "shop_section", key_id).upper()
                if "REMOV" in key_name:
                    return f"移除卡牌{price_s}"
                shop_zh = {
                    "CHARACTER_CARD": "购买职业卡牌",
                    "COLORLESS_CARD": "购买无色卡牌",
                    "POTION": "购买药水",
                    "RELIC": "购买遗物",
                }.get(key_name, f"商店: {_prettify_id(key_name)}")
                return f"{shop_zh}{price_s}"
            if okind == int(OptionKind.REST_OPTION):
                key_name = _vocab_name(vocab, "rest_option", key_id).upper()
                zh = {
                    "HEAL": "休息回血", "SMITH": "锻造升级", "DIG": "挖掘遗物",
                    "LIFT": "举重加力", "TOKE": "移除卡牌", "RECALL": "回忆",
                    "MEND": "修补", "HATCH": "孵化", "COOK": "烹饪",
                    "CLONE": "复制卡牌", "EVOLVE": "进化", "KINDLE": "点燃", "RESTORE": "恢复",
                }.get(key_name, _prettify_id(key_name))
                return zh
            if okind == int(OptionKind.REWARD_ITEM):
                if ref_label:
                    return f"拾取 {ref_label}"
                key_name = _vocab_name(vocab, "enum:RewardType", key_id)
                rew_zh = {
                    "Card": "打开选牌奖励", "Gold": "拾取金币", "Potion": "拾取药水", "Relic": "拾取遗物",
                    "RemoveCard": "移除卡牌", "UpgradeCard": "升级卡牌", "SpecialCard": "特殊卡牌",
                }.get(key_name, f"拾取 {_prettify_id(key_name)}")
                amt = int(opts[src_r, int(OptionCol.AMOUNT)])
                return rew_zh + (f" ({amt})" if amt > 0 else "")
            if okind == int(OptionKind.TREASURE_RELIC):
                return f"拿取 {ref_label or _prettify_id(_vocab_name(vocab, 'relic', key_id))}"
            if okind == int(OptionKind.EVENT_OPTION):
                raw_ev = _vocab_name(vocab, "event_option_key", key_id)
                ev_zh = loc.title("events", raw_ev)
                return ev_zh + (f" [{ref_label}]" if ref_label else "") + price_s
            if okind == int(OptionKind.CARD_REWARD_ALT):
                alt_k = _vocab_name(vocab, "card_reward_alt", key_id).upper()
                alt_zh = {"REROLL": "重随卡牌", "SACRIFICE": "献祭", "SKIP": "跳过"}.get(alt_k, _prettify_id(alt_k))
                return f"{alt_zh}{price_s}"
            if okind == int(OptionKind.CONFIRM_CHOICE):
                ck = _vocab_name(vocab, "confirm_key", key_id).upper()
                ck_zh = {"YES": "确认", "NO": "取消"}.get(ck, _prettify_id(ck))
                return ck_zh
            return f"{ref_label or f'选项#{src_r + 1}'}{price_s}"
        return f"选项 #{src_r + 1}"

    if verb == int(Verb.CRYSTAL_CLICK):
        return f"点击水晶格 #{src_r}"

    try:
        vname = Verb(verb).name
    except Exception:
        vname = f"VERB_{verb}"
    return f"{vname} #{src_r}{tgt_str}"


def _decode_ref_entity(frame: Frame, vocab: Any, loc: LocLookup, ref_t: int, ref_r: int) -> str:
    if ref_r < 0:
        return ""
    if ref_t == int(Table.CARDS):
        tbl = frame.tables[int(Table.CARDS)]
        if tbl is not None and ref_r < tbl.shape[0]:
            return _format_card_name(vocab, loc, int(tbl[ref_r, int(CardCol.CARD_ID)]), int(tbl[ref_r, int(CardCol.UPGRADE_LEVEL)]))
    elif ref_t == int(Table.RELICS):
        tbl = frame.tables[int(Table.RELICS)]
        if tbl is not None and ref_r < tbl.shape[0]:
            return _format_relic_name(vocab, loc, int(tbl[ref_r, int(RelicCol.RELIC_ID)]))
    elif ref_t == int(Table.POTIONS):
        tbl = frame.tables[int(Table.POTIONS)]
        if tbl is not None and ref_r < tbl.shape[0]:
            return _format_potion_name(vocab, loc, int(tbl[ref_r, int(PotionCol.POTION_ID)]))
    return ""


def analyze_value_distribution(value_logits: Tensor | None, val_centers: Tensor | None, scalar_value: float) -> dict[str, Any]:
    """Step 2: Exact 51-bin HL-Gauss value distribution summary & risk classification."""
    if value_logits is None or val_centers is None:
        return {
            "available": False,
            "mean": _safe_float(scalar_value),
            "std": 0.0,
            "risk_label": "标量价值头",
            "risk_level": "neutral",
            "bins": [],
        }

    logits = value_logits.detach().float().view(-1).cpu().numpy()
    centers = val_centers.detach().float().view(-1).cpu().numpy()
    if logits.shape != centers.shape or logits.size < 2:
        return {"available": False, "mean": _safe_float(scalar_value), "std": 0.0, "risk_label": "未知", "risk_level": "neutral", "bins": []}

    logits = logits - float(np.max(logits))
    probs = np.exp(logits)
    probs = probs / float(np.sum(probs))

    mean = float(np.sum(probs * centers))
    var = float(np.sum(probs * (centers - mean) ** 2))
    std = math.sqrt(max(0.0, var))

    cdf = np.cumsum(probs)
    p10 = float(centers[min(len(centers) - 1, int(np.searchsorted(cdf, 0.10)))])
    p50 = float(centers[min(len(centers) - 1, int(np.searchsorted(cdf, 0.50)))])
    p90 = float(centers[min(len(centers) - 1, int(np.searchsorted(cdf, 0.90)))])

    # Tail probabilities (remember win=+1, death=-0.1, +floor/elite/boss shaping)
    p_low = float(np.sum(probs[centers < 0.25]))
    p_high = float(np.sum(probs[centers >= 0.85]))

    # Smooth 3-bin kernel to detect genuine multi-modality (peaks separated by >= 6 bins)
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth = np.convolve(probs, kernel, mode="same")
    peaks: list[tuple[int, float]] = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] > smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] >= 0.025:
            peaks.append((i, float(smooth[i])))
    # Keep peaks separated by at least 6 bins (~0.35 value units)
    peaks.sort(key=lambda x: -x[1])
    distinct_peaks: list[tuple[int, float]] = []
    for idx, h in peaks:
        if all(abs(idx - p_idx) >= 6 for p_idx, _ in distinct_peaks):
            distinct_peaks.append((idx, h))

    bimodal = len(distinct_peaks) >= 2 and distinct_peaks[1][1] >= 0.22 * distinct_peaks[0][1]

    if bimodal:
        risk_label = "双峰分叉（成败两极分化）"
        risk_level = "bimodal"
    elif std >= 0.42:
        risk_label = "高方差波动（局势悬念大）"
        risk_level = "high"
    elif std <= 0.20:
        risk_label = "稳健单峰（走势高度确定）"
        risk_level = "low"
    else:
        risk_label = "中等方差（常规局势）"
        risk_level = "medium"

    return {
        "available": True,
        "n_bins": int(len(centers)),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "p10": round(p10, 3),
        "p50": round(p50, 3),
        "p90": round(p90, 3),
        "p_low": round(p_low, 4),
        "p_high": round(p_high, 4),
        "bimodal": bimodal,
        "peak_centers": [round(float(centers[idx]), 2) for idx, _ in distinct_peaks[:3]],
        "risk_label": risk_label,
        "risk_level": risk_level,
        "bins": [
            {"c": round(float(c), 3), "p": round(float(p), 5)}
            for c, p in zip(centers, probs)
        ],
    }


def extract_situation_signals(frame: Frame, vocab: Any, loc: LocLookup) -> list[dict[str, str]]:
    """Extract verified public-state tactical & macro concept signals directly from Frame."""
    signals: list[dict[str, str]] = []
    gv = frame.gvals
    kind = int(gv[int(G.KIND)])
    in_combat = bool(gv[int(G.IN_COMBAT)])
    act_idx = int(gv[int(G.ACT_INDEX)])
    total_floor = int(gv[int(G.TOTAL_FLOOR)])
    acting_seat = int(gv[int(G.ACTING_SEAT)])

    seats = frame.tables[int(Table.SEATS)]
    hp, max_hp, block, gold, pot_slots, energy = 0, 1, 0, 0, 0, 0
    hand_cnt, draw_cnt, disc_cnt, deck_cnt = 0, 0, 0, 0
    cards_played_turn = 0
    if seats is not None and 0 <= acting_seat < seats.shape[0]:
        sr = seats[acting_seat]
        hp = int(sr[int(SeatCol.HP)])
        max_hp = max(1, int(sr[int(SeatCol.MAX_HP)]))
        block = int(sr[int(SeatCol.BLOCK)])
        gold = int(sr[int(SeatCol.GOLD)])
        pot_slots = int(sr[int(SeatCol.POTION_SLOTS)])
        energy = int(sr[int(SeatCol.ENERGY)])
        hand_cnt = int(sr[int(SeatCol.HAND_COUNT)])
        draw_cnt = int(sr[int(SeatCol.DRAW_COUNT)])
        disc_cnt = int(sr[int(SeatCol.DISCARD_COUNT)])
        deck_cnt = int(sr[int(SeatCol.DECK_COUNT)])
        cards_played_turn = int(sr[int(SeatCol.CARDS_PLAYED_TURN)])

    # Boss info
    boss1 = _format_encounter_name(vocab, loc, int(gv[int(G.BOSS_ENCOUNTER)]))
    boss2 = _format_encounter_name(vocab, loc, int(gv[int(G.SECOND_BOSS_ENCOUNTER)]))
    if boss1:
        b_txt = f"本幕关底 Boss: {boss1}" + (f" + 第二Boss: {boss2}" if boss2 else "")
        signals.append({"tag": "关底目标", "text": b_txt, "tone": "info"})

    # Act 3 double-boss awareness
    if act_idx >= 2 and total_floor in (47, 48) and boss2:
        signals.append({
            "tag": "双Boss节奏",
            "text": "当前处于第三幕双 Boss 第一战前/战中，注意为第二场 Boss 保留关键药水与血量缓冲",
            "tone": "warn",
        })

    # Owned potions count
    pots = frame.tables[int(Table.POTIONS)]
    owned_pots = 0
    if pots is not None:
        for r in range(pots.shape[0]):
            if int(pots[r, int(PotionCol.ZONE)]) == int(ItemZone.OWNED) and int(pots[r, int(PotionCol.POTION_ID)]) > 1:
                owned_pots += 1

    # Armed / counter relics check
    relics = frame.tables[int(Table.RELICS)]
    if relics is not None:
        for r in range(relics.shape[0]):
            if int(relics[r, int(RelicCol.ZONE)]) != int(ItemZone.OWNED):
                continue
            rid = int(relics[r, int(RelicCol.RELIC_ID)])
            rraw = _vocab_name(vocab, "relic", rid).upper()
            rname = _format_relic_name(vocab, loc, rid)
            ctr = int(relics[r, int(RelicCol.COUNTER)])
            status = int(relics[r, int(RelicCol.STATUS)])
            if "PEN_NIB" in rraw and ctr == 9:
                signals.append({"tag": "遗物就绪", "text": f"{rname} 计数=9（下一张攻击牌双倍伤害！）", "tone": "gold"})
            elif "POCKETWATCH" in rraw and in_combat:
                rem = max(0, 3 - cards_played_turn)
                signals.append({
                    "tag": "遗物计数",
                    "text": f"{rname}: 本回合已打 {cards_played_turn} 张" + (f"（再打≤{rem}张下回合抽+3）" if cards_played_turn <= 3 else "（已超过3张阈值）"),
                    "tone": "gold" if cards_played_turn == 3 else "info",
                })
            elif "VELVET_CHOKER" in rraw and in_combat:
                signals.append({"tag": "出牌限制", "text": f"{rname}: 本回合已打 {cards_played_turn}/6 张牌", "tone": "warn" if cards_played_turn >= 4 else "info"})
            elif "SOZU" in rraw:
                signals.append({"tag": "遗物约束", "text": f"{rname} 生效（无法获得新药水，现有药水更珍贵）", "tone": "info"})
            elif status == 1 and ("VAMBRACE" in rraw or "THROWING_AXE" in rraw or "PAELS_LEGION" in rraw):
                signals.append({"tag": "遗物激活", "text": f"{rname} 处于激活状态", "tone": "gold"})

    # Combat tactical summary
    if in_combat:
        creatures = frame.tables[int(Table.CREATURES)]
        intents = frame.tables[int(Table.INTENTS)]
        powers = frame.tables[int(Table.POWERS)]
        total_incoming = 0
        foe_notes: list[str] = []
        if creatures is not None:
            for ci in range(creatures.shape[0]):
                if int(creatures[ci, int(CreatureCol.KIND)]) != int(CreatureKind.ENEMY):
                    continue
                if int(creatures[ci, int(CreatureCol.ALIVE)]) == 0:
                    continue
                ename = _format_monster_name(vocab, loc, int(creatures[ci, int(CreatureCol.MODEL_ID)]))
                ehp = int(creatures[ci, int(CreatureCol.HP)])
                eblk = int(creatures[ci, int(CreatureCol.BLOCK)])
                poison_next = int(creatures[ci, int(CreatureCol.POISON_NEXT_TURN)])
                if poison_next >= ehp and ehp > 0:
                    foe_notes.append(f"{ename} 中毒下回合预计致死 ({poison_next}≥{ehp})")
                if intents is not None:
                    ioff = int(creatures[ci, int(CreatureCol.INTENT_OFF)])
                    icnt = int(creatures[ci, int(CreatureCol.INTENT_CNT)])
                    for ii in range(ioff, min(intents.shape[0], ioff + icnt)):
                        dmg = int(intents[ii, int(IntentCol.DMG_SEAT0) + max(0, min(3, acting_seat))])
                        hits = max(1, int(intents[ii, int(IntentCol.HITS)]))
                        if dmg > 0:
                            total_incoming += dmg * hits
                if powers is not None:
                    poff = int(creatures[ci, int(CreatureCol.POWER_OFF)])
                    pcnt = int(creatures[ci, int(CreatureCol.POWER_CNT)])
                    for pi in range(poff, min(powers.shape[0], poff + pcnt)):
                        pname = _vocab_name(vocab, "power", int(powers[pi, int(PowerCol.POWER_ID)])).upper()
                        pamt = int(powers[pi, int(PowerCol.AMOUNT)])
                        if any(k in pname for k in ("ARTIFACT", "INTANGIBLE", "SLIPPERY", "ENRAGE", "THORNS", "REATTACH", "ADAPTABLE", "VITAL_SPARK", "EXPLOSIVE", "SANDPIT")):
                            foe_notes.append(f"{ename} 持有 {loc.title('powers', pname)}({pamt})")
        unblocked = max(0, total_incoming - block)
        if total_incoming > 0:
            if unblocked >= hp:
                signals.append({
                    "tag": "致命来袭",
                    "text": f"敌方本回合来袭 {total_incoming} 伤，当前格挡 {block}，净伤 {unblocked} ≥ 血量 {hp}（不防即暴毙！）",
                    "tone": "danger",
                })
            elif unblocked > 0:
                signals.append({
                    "tag": "来袭伤害",
                    "text": f"敌方本回合来袭 {total_incoming} 伤，格挡 {block}，预计掉血 -{unblocked}（剩余能量 {energy}）",
                    "tone": "warn",
                })
            else:
                signals.append({
                    "tag": "防御充足",
                    "text": f"当前格挡 {block} 已完全防住本回合 {total_incoming} 伤害（剩余能量 {energy}）",
                    "tone": "good",
                })
        else:
            signals.append({"tag": "无攻击意图", "text": f"敌方本回合无直接伤害意图（剩余能量 {energy}，抽牌堆 {draw_cnt} / 弃牌堆 {disc_cnt}）", "tone": "good"})
        for fn in foe_notes[:4]:
            signals.append({"tag": "敌方机制", "text": fn, "tone": "warn"})
    else:
        # Non-combat macro summary
        hp_pct = round(100.0 * hp / max_hp)
        signals.append({
            "tag": "当前状态",
            "text": f"血量 {hp}/{max_hp} ({hp_pct}%) ｜ 金币 {gold}G ｜ 牌库 {deck_cnt} 张 ｜ 药水 {owned_pots}/{pot_slots}",
            "tone": "danger" if hp_pct <= 35 else ("warn" if hp_pct <= 55 else "info"),
        })
        # Check owned copies on CardReward / Shop
        cards = frame.tables[int(Table.CARDS)]
        if cards is not None and kind in (int(Kind.CARD_REWARD), int(Kind.SHOP)):
            deck_counts: dict[int, tuple[int, int]] = {}  # card_id -> (total, upgraded)
            offer_ids: list[int] = []
            for r in range(cards.shape[0]):
                z = int(cards[r, int(CardCol.ZONE)])
                cid = int(cards[r, int(CardCol.CARD_ID)])
                cnt = max(1, int(cards[r, int(CardCol.COUNT)]))
                upg = int(cards[r, int(CardCol.UPGRADE_LEVEL)])
                if z == int(Zone.DECK):
                    t_c, u_c = deck_counts.get(cid, (0, 0))
                    deck_counts[cid] = (t_c + cnt, u_c + (cnt if upg > 0 else 0))
                elif z == int(Zone.OFFER):
                    offer_ids.append(cid)
            dup_notes = []
            for cid in dict.fromkeys(offer_ids):
                if cid in deck_counts:
                    tc, uc = deck_counts[cid]
                    dup_notes.append(f"{_format_card_name(vocab, loc, cid)} 已有 {tc} 张" + (f"({uc}强化)" if uc > 0 else ""))
            if dup_notes:
                signals.append({"tag": "已有同名牌", "text": " ｜ ".join(dup_notes[:4]), "tone": "info"})

    return signals


def _safe_slot(layout: Any, ent: Ent, col: int) -> int:
    try:
        return int(layout.slot(ent, col))
    except Exception:
        return -1


MAX_DECREMENT_ITEMS = 6


def _build_entity_mask_groups(
    frame: Frame,
    sample: Sample,
    layout: Any,
    vocab: Any,
    loc: LocLookup,
    n_tokens: int,
    protected_tok_idxs: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-entity LOO targets without collapsing multiple copies together.

    Returns ``(mask_groups, decrement_items)``:
      - ``mask_groups``: single tokens (enemies, hand cards, relics, potions, orbs, and single-copy
        deck/draw/discard cards) evaluated via batched Transformer attention masking.
      - ``decrement_items``: multiset card tokens with ``COUNT > 1`` (e.g. Strike x4 / Defend x4),
        evaluated by decrementing ``COUNT`` by ONLY 1 copy (``c -> c - 1``) instead of deleting
        all copies at once!
    """
    types = sample.types[:n_tokens]
    raw = sample.raw[:n_tokens]

    card_zone_slot = _safe_slot(layout, Ent.CARD, CardCol.ZONE)
    card_id_slot = _safe_slot(layout, Ent.CARD, CardCol.CARD_ID)
    card_upg_slot = _safe_slot(layout, Ent.CARD, CardCol.UPGRADE_LEVEL)
    card_cnt_slot = _safe_slot(layout, Ent.CARD, CardCol.COUNT)
    card_pos_slot = _safe_slot(layout, Ent.CARD, CardCol.POS)
    relic_id_slot = _safe_slot(layout, Ent.RELIC, RelicCol.RELIC_ID)
    relic_zone_slot = _safe_slot(layout, Ent.RELIC, RelicCol.ZONE)
    pot_id_slot = _safe_slot(layout, Ent.POTION, PotionCol.POTION_ID)
    pot_zone_slot = _safe_slot(layout, Ent.POTION, PotionCol.ZONE)
    cre_kind_slot = _safe_slot(layout, Ent.CREATURE, CreatureCol.KIND)
    cre_hp_slot = _safe_slot(layout, Ent.CREATURE, CreatureCol.HP)
    cre_alive_slot = _safe_slot(layout, Ent.CREATURE, CreatureCol.ALIVE)
    orb_id_slot = _safe_slot(layout, Ent.ORB, OrbCol.ORB_ID)

    creatures_tbl = frame.tables[int(Table.CREATURES)]
    cre_seq = 0

    groups: list[dict[str, Any]] = []
    decrement_items: list[dict[str, Any]] = []
    hand_groups: list[dict[str, Any]] = []
    single_pile_groups: list[dict[str, Any]] = []
    relic_groups: list[dict[str, Any]] = []
    potion_groups: list[dict[str, Any]] = []
    enemy_groups: list[dict[str, Any]] = []
    orb_groups: list[dict[str, Any]] = []
    map_tokens: list[int] = []

    hand_name_counts: dict[str, int] = {}

    for i in range(n_tokens):
        ent = int(types[i])
        if ent == int(Ent.CREATURE):
            row_i = cre_seq
            cre_seq += 1
            if i in protected_tok_idxs:
                continue
            ck = int(raw[i, cre_kind_slot]) if cre_kind_slot >= 0 else 0
            alive = int(raw[i, cre_alive_slot]) if cre_alive_slot >= 0 else 1
            if ck == int(CreatureKind.ENEMY) and alive != 0:
                if creatures_tbl is not None and row_i < creatures_tbl.shape[0]:
                    mid = int(creatures_tbl[row_i, int(CreatureCol.MODEL_ID)])
                    hp = int(creatures_tbl[row_i, int(CreatureCol.HP)])
                else:
                    mid = 0
                    hp = int(raw[i, cre_hp_slot]) if cre_hp_slot >= 0 else 0
                enemy_groups.append({
                    "key": f"enemy:{i}",
                    "category": "敌人",
                    "label": f"{_format_monster_name(vocab, loc, mid)} ({hp}HP)",
                    "tokens": [i],
                    "priority": 100,
                })
            continue
        if ent in (int(Ent.GLOBAL), int(Ent.DECISION), int(Ent.SEAT), int(Ent.PAD)):
            continue
        if i in protected_tok_idxs:
            continue

        if ent == int(Ent.RELIC):
            rz = int(raw[i, relic_zone_slot]) if relic_zone_slot >= 0 else int(ItemZone.OWNED)
            rid = int(raw[i, relic_id_slot]) if relic_id_slot >= 0 else 0
            if rz == int(ItemZone.OWNED) and rid > 1:
                relic_groups.append({
                    "key": f"relic:{rid}:{i}",
                    "category": "遗物",
                    "label": _format_relic_name(vocab, loc, rid),
                    "tokens": [i],
                    "priority": 90,
                })
        elif ent == int(Ent.POTION):
            pz = int(raw[i, pot_zone_slot]) if pot_zone_slot >= 0 else int(ItemZone.OWNED)
            pid = int(raw[i, pot_id_slot]) if pot_id_slot >= 0 else 0
            if pz == int(ItemZone.OWNED) and pid > 1:
                potion_groups.append({
                    "key": f"potion:{pid}:{i}",
                    "category": "药水",
                    "label": _format_potion_name(vocab, loc, pid),
                    "tokens": [i],
                    "priority": 85,
                })
        elif ent == int(Ent.ORB):
            oid = int(raw[i, orb_id_slot]) if orb_id_slot >= 0 else 0
            if oid > 1:
                orb_groups.append({
                    "key": f"orb:{oid}:{i}",
                    "category": "充能球",
                    "label": _format_orb_name(vocab, loc, oid),
                    "tokens": [i],
                    "priority": 80,
                })
        elif ent == int(Ent.CARD):
            z = int(raw[i, card_zone_slot]) if card_zone_slot >= 0 else 0
            cid = int(raw[i, card_id_slot]) if card_id_slot >= 0 else 0
            upg = int(raw[i, card_upg_slot]) if card_upg_slot >= 0 else 0
            cnt = max(1, int(raw[i, card_cnt_slot])) if card_cnt_slot >= 0 else 1
            if cid <= 1:
                continue
            cname = _format_card_name(vocab, loc, cid, upg)
            if z == int(Zone.HAND):
                hpos = int(raw[i, card_pos_slot]) if card_pos_slot >= 0 else len(hand_groups)
                hand_name_counts[cname] = hand_name_counts.get(cname, 0) + 1
                hand_groups.append({
                    "key": f"hand:{i}",
                    "category": "手牌",
                    "label": cname,
                    "_base_label": cname,
                    "_hand_pos": hpos + 1,
                    "tokens": [i],
                    "priority": 95,
                })
            elif z in (int(Zone.DECK), int(Zone.DRAW), int(Zone.DISCARD)):
                z_tag = "牌组" if z == int(Zone.DECK) else ("抽牌堆" if z == int(Zone.DRAW) else "弃牌堆")
                raw_id = _vocab_name(vocab, "card", cid).upper()
                is_basic = raw_id.startswith(("STRIKE_", "DEFEND_"))
                base_prio = (70 if z == int(Zone.DECK) else 65) - (12 if is_basic else 0)
                if cnt > 1 and card_cnt_slot >= 0:
                    # Evaluate removing ONLY ONE copy (COUNT: cnt -> cnt - 1), NOT all copies!
                    decrement_items.append({
                        "key": f"card1:{z_tag}:{cid}:{upg}:{i}",
                        "category": z_tag,
                        "label": f"{cname} ×{cnt}",
                        "single_copy": True,
                        "token_idx": i,
                        "zone": z,
                        "old_count": cnt,
                        "new_count": cnt - 1,
                        "priority": base_prio,
                    })
                else:
                    single_pile_groups.append({
                        "key": f"card:{z_tag}:{cid}:{upg}:{i}",
                        "category": z_tag,
                        "label": cname,
                        "tokens": [i],
                        "priority": base_prio,
                    })
        elif ent == int(Ent.MAP_NODE):
            # Map route counterfactual is evaluated via _run_future_map_loo (masking POINT_TYPE on future
            # nodes only, never deleting 70+ tokens from attn_mask which causes attention-sink OOD shift).
            pass

    # Disambiguate duplicate hand card names (e.g. 打击(手牌1) vs 打击(手牌3))
    for hg in hand_groups:
        bl = hg.pop("_base_label")
        hp = hg.pop("_hand_pos")
        if hand_name_counts.get(bl, 0) > 1:
            hg["label"] = f"{bl} (手牌{hp})"

    groups.extend(enemy_groups)
    groups.extend(hand_groups)
    groups.extend(relic_groups)
    groups.extend(potion_groups)
    groups.extend(orb_groups)
    groups.extend(single_pile_groups)

    groups.sort(key=lambda g: (-g["priority"], g["label"]))
    decrement_items.sort(key=lambda g: (-g["priority"], g["label"]))
    return groups[:MAX_LOO_GROUPS], decrement_items[:MAX_DECREMENT_ITEMS]


def _run_single_card_decrements(
    net: Any,
    raw_score_box: list[Any],
    dev_batch: Mapping[str, Tensor],
    layout: Any,
    decrement_items: Sequence[dict[str, Any]],
    n_act: int,
    device: torch.device,
    bf16_enabled: bool,
    base_pwin: float,
    base_value: float,
) -> list[dict[str, Any]]:
    """For multiset cards with COUNT > 1, decrement COUNT by exactly 1 copy (c -> c - 1)."""
    if not decrement_items:
        return []
    card_cnt_slot = _safe_slot(layout, Ent.CARD, CardCol.COUNT)
    if card_cnt_slot < 0:
        return []
    seat_deck_slot = _safe_slot(layout, Ent.SEAT, SeatCol.DECK_COUNT)
    seat_draw_slot = _safe_slot(layout, Ent.SEAT, SeatCol.DRAW_COUNT)
    seat_disc_slot = _safe_slot(layout, Ent.SEAT, SeatCol.DISCARD_COUNT)

    dest_cpu = dev_batch["dest"].detach().cpu().numpy()
    types_cpu = dev_batch["types"].detach().cpu().numpy()
    dest_to_raw: dict[int, int] = {int(d): r for r, d in enumerate(dest_cpu)}
    # Acting seat token row in raw (first Ent.SEAT row)
    seat_raw_idx = next((r for r, t in enumerate(types_cpu) if int(t) == int(Ent.SEAT)), -1)

    results: list[dict[str, Any]] = []
    orig_raw = dev_batch["raw"]
    for item in decrement_items:
        raw_idx = dest_to_raw.get(int(item["token_idx"]), -1)
        if raw_idx < 0:
            continue
        mod_raw = orig_raw.clone()
        mod_raw[raw_idx, card_cnt_slot] = int(item["new_count"])
        if seat_raw_idx >= 0:
            z = int(item["zone"])
            s_slot = seat_deck_slot if z == int(Zone.DECK) else (seat_draw_slot if z == int(Zone.DRAW) else seat_disc_slot)
            if s_slot >= 0:
                cur_s = int(mod_raw[seat_raw_idx, s_slot].item())
                if cur_s > 0:
                    mod_raw[seat_raw_idx, s_slot] = cur_s - 1
        mod_batch = dict(dev_batch)
        mod_batch["raw"] = mod_raw
        try:
            raw_score_box[0] = None
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
                out_d = net(mod_batch)
                raw_t = raw_score_box[0]
            d_logits = (
                raw_t.view(1, -1)[0, :n_act].float().cpu().numpy()
                if raw_t is not None
                else out_d["logits"][0, :n_act].float().cpu().numpy()
            )
            d_pwin = _safe_float(float(torch.sigmoid(out_d["pwin_logit"][0]).float().cpu()), base_pwin)
            d_val = _safe_float(float(out_d["value"][0].float().cpu()), base_value)
            results.append({
                "key": item["key"],
                "category": item["category"],
                "label": item["label"],
                "single_copy": True,
                "logits": [round(_safe_float(v), 4) for v in d_logits.tolist()],
                "delta_pwin": round(_safe_float(base_pwin - d_pwin), 4),
                "delta_value": round(_safe_float(base_value - d_val), 4),
            })
        except Exception as e:
            log.debug("xai_mod: single-card decrement failed for %s: %s", item["label"], e)
        finally:
            raw_score_box[0] = None
    return results


def _run_boss_loo(
    net: Any,
    raw_score_box: list[Any],
    frame: Frame,
    vocab: Any,
    loc: LocLookup,
    dev_batch: Mapping[str, Tensor],
    layout: Any,
    n_act: int,
    device: torch.device,
    bf16_enabled: bool,
    base_pwin: float,
    base_value: float,
) -> dict[str, Any] | None:
    """Dedicated LOO perturbation masking out the Act Boss (G.BOSS_ENCOUNTER & SECOND_BOSS_ENCOUNTER)."""
    gv = frame.gvals
    b1_id = int(gv[int(G.BOSS_ENCOUNTER)])
    b2_id = int(gv[int(G.SECOND_BOSS_ENCOUNTER)])
    if b1_id <= 1 and b2_id <= 1:
        return None
    b1_slot = _safe_slot(layout, Ent.GLOBAL, G.BOSS_ENCOUNTER)
    b2_slot = _safe_slot(layout, Ent.GLOBAL, G.SECOND_BOSS_ENCOUNTER)
    if b1_slot < 0 and b2_slot < 0:
        return None

    types_cpu = dev_batch["types"].detach().cpu().numpy()
    glob_raw_idx = next((r for r, t in enumerate(types_cpu) if int(t) == int(Ent.GLOBAL)), -1)
    if glob_raw_idx < 0:
        return None

    b1_name = _format_encounter_name(vocab, loc, b1_id)
    b2_name = _format_encounter_name(vocab, loc, b2_id)
    if b1_name and b2_name:
        boss_label = f"{b1_name} + {b2_name}"
    else:
        boss_label = b1_name or b2_name
    if not boss_label:
        return None

    mod_raw = dev_batch["raw"].clone()
    if b1_slot >= 0:
        mod_raw[glob_raw_idx, b1_slot] = 0
    if b2_slot >= 0:
        mod_raw[glob_raw_idx, b2_slot] = 0
    mod_batch = dict(dev_batch)
    mod_batch["raw"] = mod_raw
    try:
        raw_score_box[0] = None
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
            out_b = net(mod_batch)
            raw_t = raw_score_box[0]
        b_logits = (
            raw_t.view(1, -1)[0, :n_act].float().cpu().numpy()
            if raw_t is not None
            else out_b["logits"][0, :n_act].float().cpu().numpy()
        )
        b_pwin = _safe_float(float(torch.sigmoid(out_b["pwin_logit"][0]).float().cpu()), base_pwin)
        b_val = _safe_float(float(out_b["value"][0].float().cpu()), base_value)
        return {
            "key": "boss:act",
            "category": "幕终Boss",
            "label": boss_label,
            "logits": [round(_safe_float(v), 4) for v in b_logits.tolist()],
            "delta_pwin": round(_safe_float(base_pwin - b_pwin), 4),
            "delta_value": round(_safe_float(base_value - b_val), 4),
        }
    except Exception as e:
        log.debug("xai_mod: boss LOO failed: %s", e)
        return None
    finally:
        raw_score_box[0] = None


def _run_future_map_loo(
    net: Any,
    raw_score_box: list[Any],
    frame: Frame,
    dev_batch: Mapping[str, Tensor],
    layout: Any,
    n_act: int,
    device: torch.device,
    bf16_enabled: bool,
    base_pwin: float,
    base_value: float,
) -> dict[str, Any] | None:
    """In-distribution future-map LOO: masks POINT_TYPE/RESOLVED_ROOM ONLY on upcoming map nodes (ROW > CUR_ROW).

    Avoids both bugs of deleting all Ent.MAP_NODE tokens from attn_mask:
      1. On post-Boss reward screens (Act F17, CUR_ROW >= MAP_ROWS - 1), there are 0 upcoming nodes -> returns None.
      2. Preserves exact sequence length so Transformer attention-sink mass does not create artificial OOD shifts.
    """
    gv = frame.gvals
    if int(gv[int(G.IN_COMBAT)]) != 0:
        return None
    cur_row = int(gv[int(G.CUR_ROW)])
    map_rows = int(gv[int(G.MAP_ROWS)])
    if map_rows > 0 and cur_row >= map_rows - 1:
        return None

    row_slot = _safe_slot(layout, Ent.MAP_NODE, MapNodeCol.ROW)
    pt_slot = _safe_slot(layout, Ent.MAP_NODE, MapNodeCol.POINT_TYPE)
    res_slot = _safe_slot(layout, Ent.MAP_NODE, MapNodeCol.RESOLVED_ROOM)
    if row_slot < 0 or pt_slot < 0:
        return None

    types_cpu = dev_batch["types"].detach().cpu().numpy()
    raw_cpu = dev_batch["raw"].detach().cpu().numpy()
    future_rows: list[int] = []
    for r, t in enumerate(types_cpu):
        if int(t) != int(Ent.MAP_NODE):
            continue
        mrow = int(raw_cpu[r, row_slot])
        if cur_row < 0 or mrow > cur_row:
            if int(raw_cpu[r, pt_slot]) > 1:
                future_rows.append(r)

    if not future_rows:
        return None

    mod_raw = dev_batch["raw"].clone()
    idx_t = torch.tensor(future_rows, dtype=torch.long, device=mod_raw.device)
    mod_raw[idx_t, pt_slot] = 0
    if res_slot >= 0:
        mod_raw[idx_t, res_slot] = 0
    mod_batch = dict(dev_batch)
    mod_batch["raw"] = mod_raw
    try:
        raw_score_box[0] = None
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
            out_m = net(mod_batch)
            raw_t = raw_score_box[0]
        m_logits = (
            raw_t.view(1, -1)[0, :n_act].float().cpu().numpy()
            if raw_t is not None
            else out_m["logits"][0, :n_act].float().cpu().numpy()
        )
        m_pwin = _safe_float(float(torch.sigmoid(out_m["pwin_logit"][0]).float().cpu()), base_pwin)
        m_val = _safe_float(float(out_m["value"][0].float().cpu()), base_value)
        return {
            "key": "map:future",
            "category": "地图",
            "label": f"后续地图路线 ({len(future_rows)}节点)",
            "logits": [round(_safe_float(v), 4) for v in m_logits.tolist()],
            "delta_pwin": round(_safe_float(base_pwin - m_pwin), 4),
            "delta_value": round(_safe_float(base_value - m_val), 4),
        }
    except Exception as e:
        log.debug("xai_mod: future map LOO failed: %s", e)
        return None
    finally:
        raw_score_box[0] = None


def _extract_action_ref_indices(dev_batch: Mapping[str, Tensor], T: int, A: int) -> Tensor:
    """Reproduce SpireNet._forward's exact ``ra`` token reference indices for B=1."""
    Nk = int(dev_batch["kid_mask"].shape[0])
    Nv = int(dev_batch["var_mask"].shape[0])
    a0 = T + Nk + Nv
    N = a0 + A
    dest = dev_batch["dest"]
    rel = dev_batch["rel"]
    R = torch.full((N + 2, 3), N, dtype=torch.long, device=rel.device).index_copy(0, dest, rel)[: N + 1]
    return R[a0:N].reshape(-1)


def _run_entity_loo_batched(
    net: Any,
    dev_batch: Mapping[str, Tensor],
    groups: Sequence[dict[str, Any]],
    n_act: int,
    device: torch.device,
    bf16_enabled: bool,
) -> tuple[list[dict[str, Any]], float]:
    """Exact Batched Entity Leave-One-Out via Transformer attention masking.

    Captures exact pre-Transformer (h_pre, attn_mask, c, char_id), exact post-Transformer residual
    delta (h_post_ref - h_norm_ref), and exact action-head base bias so row 0 (unmasked) matches
    SpireNet.forward bit-for-bit across all 6 character architectures.
    """
    if not groups or len(net.blocks) == 0:
        return [], 0.0

    captured: dict[str, Any] = {}
    hooks = []

    def _blk0_pre(_mod: Any, args: tuple[Any, ...]) -> None:
        captured["h_pre"] = args[0].detach()
        captured["attn_mask"] = args[1].detach()
        captured["c"] = args[2].detach()
        captured["char_id"] = args[3].detach() if len(args) > 3 and args[3] is not None else None

    def _out_norm_post(_mod: Any, _args: tuple[Any, ...], output: Any) -> None:
        captured["h_norm_ref"] = output.detach()

    def _act_refs_post(_mod: Any, _args: tuple[Any, ...], output: Any) -> None:
        captured["act_refs_out_ref"] = output.detach()

    def _act_ctx_post(_mod: Any, _args: tuple[Any, ...], output: Any) -> None:
        captured["act_ctx_out_ref"] = output.detach()

    def _act_score_pre(_mod: Any, args: tuple[Any, ...]) -> None:
        captured["a_ref"] = args[0].detach()

    hooks.append(net.blocks[0].register_forward_pre_hook(_blk0_pre))
    hooks.append(net.out_norm.register_forward_hook(_out_norm_post))
    hooks.append(net.act_refs.register_forward_hook(_act_refs_post))
    hooks.append(net.act_ctx.register_forward_hook(_act_ctx_post))
    hooks.append(net.act_score.register_forward_pre_hook(_act_score_pre))

    try:
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
            ref_out, h_post_ref, _c_ref = net._forward(dev_batch)
    finally:
        for hk in hooks:
            hk.remove()

    h_pre: Tensor = captured["h_pre"]  # [1, T, d]
    attn_mask: Tensor = captured["attn_mask"]  # [1, 1, 1, T]
    c: Tensor = captured["c"]  # [1, d_c]
    char_id: Tensor | None = captured["char_id"]
    h_norm_ref: Tensor = captured["h_norm_ref"]  # [1, T, d]
    a_ref: Tensor = captured["a_ref"]  # [A, d]
    act_refs_out_ref: Tensor = captured["act_refs_out_ref"]  # [A, d]
    act_ctx_out_ref: Tensor = captured["act_ctx_out_ref"]  # [1, d]

    _, T, d = h_pre.shape
    A = int(dev_batch["act_mask"].shape[1])

    # Exact additive residuals that do not depend on self.blocks
    h_post_delta = h_post_ref.detach() - h_norm_ref  # [1, T, d]
    base_act_bias = a_ref - act_refs_out_ref - act_ctx_out_ref.repeat_interleave(A, 0)  # [A, d]
    ra = _extract_action_ref_indices(dev_batch, T, A)  # [A * 3]
    valid_ra = ra < T
    safe_ra = ra.clamp(0, T - 1)

    # Optional mend_target_gate handling
    mend_gate = getattr(net, "mend_target_gate", None)
    mend_is_target: Tensor | None = None
    if mend_gate is not None:
        target = ra.view(A, 3)[:, 1]
        n_seats = int(dev_batch["cond"][0, 1].item())
        mend_is_target = (target < T) & (target >= 2) & (target < 2 + n_seats)

    # Row 0 = unmasked parity check, Rows 1..K = masked entity groups
    K = len(groups)
    B_all = K + 1
    h_bat = h_pre.expand(B_all, T, d).contiguous()
    m_bat = attn_mask.expand(B_all, 1, 1, T).clone()
    c_bat = c.expand(B_all, -1).contiguous()
    char_bat = char_id.expand(B_all).contiguous() if char_id is not None else None

    for k, grp in enumerate(groups, start=1):
        for tidx in grp["tokens"]:
            if 0 < tidx < T:
                m_bat[k, 0, 0, tidx] = False

    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
        x = h_bat
        for blk in net.blocks:
            x = blk(x, m_bat, c_bat, char_bat) if char_bat is not None else blk(x, m_bat, c_bat)
        x = net.out_norm(x) + h_post_delta.expand(B_all, T, d)

        # Gather action refs for all B_all rows simultaneously: x_refs [B_all, A*3, d] -> [B_all * A, 3*d]
        gathered = x[:, safe_ra, :] * valid_ra.view(1, -1, 1).to(x.dtype)
        refs = gathered.view(B_all * A, 3 * d)
        if mend_is_target is not None and mend_gate is not None:
            src_r, tgt_r, seat_r = refs.chunk(3, dim=1)
            m_flag = mend_is_target.repeat(B_all)
            scale = torch.where(m_flag, mend_gate, torch.ones_like(mend_gate)).unsqueeze(1)
            refs = torch.cat([src_r, tgt_r * scale, seat_r], dim=1)

        a_bat = (
            base_act_bias.unsqueeze(0).expand(B_all, A, d).reshape(B_all * A, d).to(x.dtype)
            + net.act_refs(refs)
            + net.act_ctx(x[:, 0]).repeat_interleave(A, 0)
        )
        logits_bat = net.act_score(a_bat).view(B_all, A)[:, :n_act].float().cpu().numpy()
        g_bat = x[:, 0]
        aux_bat = net.aux_head(g_bat).float()
        pwin_bat = torch.sigmoid(aux_bat[:, 0]).cpu().numpy()
        val_out = net._value_outputs(g_bat)
        val_bat = val_out["value"].float().cpu().numpy()

    ref_logits = ref_out["logits"][0, :n_act].float().cpu().numpy()
    legal = np.isfinite(ref_logits)
    parity_diff = float(np.max(np.abs(logits_bat[0][legal] - ref_logits[legal]))) if legal.any() else 0.0

    base_logits = logits_bat[0]
    base_pwin = float(pwin_bat[0])
    base_val = float(val_bat[0])

    results: list[dict[str, Any]] = []
    for k, grp in enumerate(groups, start=1):
        results.append({
            "key": grp["key"],
            "category": grp["category"],
            "label": grp["label"],
            "logits": [round(_safe_float(v), 4) for v in logits_bat[k].tolist()],
            "delta_pwin": round(_safe_float(base_pwin - float(pwin_bat[k])), 4),
            "delta_value": round(_safe_float(base_val - float(val_bat[k])), 4),
        })

    return results, parity_diff


def _run_module_ablation(
    net: Any,
    raw_score_box: list[Any],
    dev_batch: Mapping[str, Tensor],
    n_act: int,
    device: torch.device,
    bf16_enabled: bool,
    base_logits: np.ndarray,
    base_pwin: float,
    base_value: float,
) -> list[dict[str, Any]]:
    """Step 1B: Ablate each active zero-init white-box domain module cleanly & safely."""
    active: list[tuple[str, str, str]] = [
        (attr, title, desc)
        for attr, title, desc in _MODULE_SPECS
        if getattr(net, attr, None) is not None
    ]
    results: list[dict[str, Any]] = []
    for attr, title, desc in active:
        orig_mod = getattr(net, attr, None)
        if orig_mod is None:
            continue
        try:
            setattr(net, attr, None)
            raw_score_box[0] = None
            with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
                out_ab = net(dev_batch)
                raw_t = raw_score_box[0]
            ab_logits = (
                raw_t.view(1, -1)[0, :n_act].float().cpu().numpy()
                if raw_t is not None
                else out_ab["logits"][0, :n_act].float().cpu().numpy()
            )
            ab_pwin = _safe_float(float(torch.sigmoid(out_ab["pwin_logit"][0]).float().cpu()), base_pwin)
            ab_val = _safe_float(float(out_ab["value"][0].float().cpu()), base_value)
            max_shift = float(np.max(np.abs(base_logits - ab_logits))) if n_act > 0 else 0.0
            results.append({
                "attr": attr,
                "title": title,
                "desc": desc,
                "logits": [round(_safe_float(v), 4) for v in ab_logits.tolist()],
                "delta_pwin": round(base_pwin - ab_pwin, 4),
                "delta_value": round(base_value - ab_val, 4),
                "max_shift": round(max_shift, 4),
            })
        except Exception as e:
            log.debug("xai_mod: module ablation skipped for %s: %s", attr, e)
        finally:
            setattr(net, attr, orig_mod)
            raw_score_box[0] = None
    return results


_KEYWORD_BITS_MAP: dict[str, int] = {
    "Exhaust": 1 << 0,
    "Ethereal": 1 << 1,
    "Innate": 1 << 2,
    "Unplayable": 1 << 3,
    "Retain": 1 << 4,
    "Sly": 1 << 5,
    "Eternal": 1 << 6,
}

_RARITY_ZH: dict[str, str] = {
    "Common": "普通",
    "Uncommon": "罕见",
    "Rare": "稀有",
    "Shop": "商店",
}

_WISHLIST_CHUNK_SIZE = 16


class CatalogPools:
    """Cached draftable card & obtainable relic pools loaded from catalog.json."""

    def __init__(self, vocab_dir: Path | None) -> None:
        self.cards_by_char: dict[str, list[dict[str, Any]]] = {}
        self.relics_by_char: dict[str, list[dict[str, Any]]] = {}
        candidates: list[Path] = []
        if vocab_dir is not None:
            candidates.append(Path(vocab_dir) / "catalog.json")
        candidates.append(Path(__file__).resolve().parent.parent / "vocab" / "catalog.json")
        cat_path = next((p for p in candidates if p.is_file()), None)
        if cat_path is None:
            return
        try:
            raw = json.loads(cat_path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("xai_mod: failed to load catalog.json from %s: %s", cat_path, e)
            return

        cats = raw.get("categories", {})
        cards_cat = cats.get("card", {})
        relics_cat = cats.get("relic", {})

        for cid_str, lvls in cards_cat.items():
            if not lvls or not isinstance(lvls, list):
                continue
            c0 = lvls[0]
            ch = c0.get("character")
            rar = c0.get("rarity")
            if not ch or rar not in ("Common", "Uncommon", "Rare"):
                continue
            try:
                cid = int(cid_str)
            except ValueError:
                continue
            ec = c0.get("energy_cost")
            sc = c0.get("star_cost")
            is_x = bool(c0.get("costs_x"))
            is_sx = bool(c0.get("star_x"))
            kw_bits = 0
            for kw in c0.get("keywords") or ():
                kw_bits |= _KEYWORD_BITS_MAP.get(str(kw), 0)
            entry = {
                "id": cid,
                "rarity": rar,
                "rarity_zh": _RARITY_ZH.get(rar, rar),
                "energy_cost": 0 if (ec is None or int(ec) < 0) else int(ec),
                "star_cost": -1 if (sc is None or int(sc) < 0) else int(sc),
                "has_star": bool((sc is not None and int(sc) >= 0) or is_sx),
                "cost_flags": (1 if is_x else 0) | (4 if is_sx else 0) | (16 if ((sc is not None and int(sc) >= 0) or is_sx) else 0),
                "kw_bits": kw_bits,
            }
            self.cards_by_char.setdefault(str(ch).upper(), []).append(entry)

        all_chars = list(self.cards_by_char.keys()) or list(_CHAR_ZH.keys())
        for ch in all_chars:
            self.relics_by_char[ch] = []
        for rid_str, r0 in relics_cat.items():
            if not isinstance(r0, dict):
                continue
            rar = r0.get("rarity")
            if rar not in ("Common", "Uncommon", "Rare", "Shop"):
                continue
            if r0.get("pool") == "DEPRECATED_RELIC_POOL":
                continue
            try:
                rid = int(rid_str)
            except ValueError:
                continue
            rch = r0.get("character")
            entry = {
                "id": rid,
                "rarity": rar,
                "rarity_zh": _RARITY_ZH.get(rar, rar),
                "is_stackable": bool(r0.get("is_stackable")),
            }
            if rch is None:
                for ch in all_chars:
                    self.relics_by_char[ch].append(entry)
            else:
                ch_u = str(rch).upper()
                self.relics_by_char.setdefault(ch_u, []).append(entry)


def _lookup_vocab_id(vocab: Any, cat: str, target_name: str, default: int = 0) -> int:
    try:
        n = int(vocab.size(cat))
        for i in range(n):
            nm = str(vocab.name(cat, i))
            if nm == target_name or nm.endswith(":" + target_name):
                return i
    except Exception:
        pass
    return default


def _extract_deck_and_relic_sigs(
    frame: Frame,
    sample: Sample,
    layout: Any,
) -> tuple[bool, tuple[tuple[int, int, int], ...], tuple[int, ...], dict[int, int]]:
    """Return (has_deck_zone, deck_sig, relic_sig, owned_card_counts_by_id)."""
    acting_seat = int(frame.gvals[int(G.ACTING_SEAT)])
    if acting_seat < 0:
        acting_seat = 0
    nt = int(sample.n_tokens)

    c_zone_s = _safe_slot(layout, Ent.CARD, CardCol.ZONE)
    c_seat_s = _safe_slot(layout, Ent.CARD, CardCol.SEAT)
    c_id_s = _safe_slot(layout, Ent.CARD, CardCol.CARD_ID)
    c_upg_s = _safe_slot(layout, Ent.CARD, CardCol.UPGRADE_LEVEL)
    c_cnt_s = _safe_slot(layout, Ent.CARD, CardCol.COUNT)

    r_zone_s = _safe_slot(layout, Ent.RELIC, RelicCol.ZONE)
    r_seat_s = _safe_slot(layout, Ent.RELIC, RelicCol.SEAT)
    r_id_s = _safe_slot(layout, Ent.RELIC, RelicCol.RELIC_ID)

    deck_counts: dict[tuple[int, int], int] = {}
    combat_counts: dict[tuple[int, int], int] = {}
    owned_relics: list[int] = []

    combat_zones = (int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD), int(Zone.EXHAUST))
    for i in range(nt):
        et = int(sample.types[i])
        if et == int(Ent.CARD) and c_zone_s is not None and c_id_s is not None:
            seat = int(sample.raw[i, c_seat_s]) if c_seat_s is not None else 0
            if seat != acting_seat:
                continue
            z = int(sample.raw[i, c_zone_s])
            cid = int(sample.raw[i, c_id_s])
            upg = int(sample.raw[i, c_upg_s]) if c_upg_s is not None else 0
            cnt = max(1, int(sample.raw[i, c_cnt_s])) if c_cnt_s is not None else 1
            if z == int(Zone.DECK):
                deck_counts[(cid, upg)] = deck_counts.get((cid, upg), 0) + cnt
            elif z in combat_zones:
                combat_counts[(cid, upg)] = combat_counts.get((cid, upg), 0) + cnt
        elif et == int(Ent.RELIC) and r_zone_s is not None and r_id_s is not None:
            seat = int(sample.raw[i, r_seat_s]) if r_seat_s is not None else 0
            if seat != acting_seat:
                continue
            if int(sample.raw[i, r_zone_s]) == int(ItemZone.OWNED):
                owned_relics.append(int(sample.raw[i, r_id_s]))

    has_deck_zone = bool(deck_counts)
    src_counts = deck_counts if has_deck_zone else combat_counts
    deck_sig = tuple(sorted((cid, upg, cnt) for (cid, upg), cnt in src_counts.items()))
    owned_by_id: dict[int, int] = {}
    for (cid, _upg), cnt in src_counts.items():
        owned_by_id[cid] = owned_by_id.get(cid, 0) + cnt
    relic_sig = tuple(sorted(owned_relics))
    return has_deck_zone, deck_sig, relic_sig, owned_by_id


def _build_add_one_helpers(sample: Sample, layout: Any, vocab: Any, acting_seat: int, target_zone: int) -> dict[str, Any]:
    """Pre-resolve slot indices and static offsets for fast exact Sample construction."""
    nt = int(sample.n_tokens)
    st_card_off, st_card_rows, st_card_lv = layout.static["card"]
    st_relic_off, st_relic_rows, _ = layout.static["relic"]
    d_card = layout.derived_slot[Ent.CARD]
    d_relic = layout.derived_slot[Ent.RELIC]
    cs = {
        c: layout.slot(Ent.CARD, c)
        for c in (
            CardCol.ZONE, CardCol.SEAT, CardCol.POS, CardCol.CARD_ID, CardCol.COUNT,
            CardCol.UPGRADE_LEVEL, CardCol.ENERGY_COST, CardCol.COST_FLAGS, CardCol.ENERGY_COST_COLOR,
            CardCol.STAR_COST, CardCol.STAR_COST_COLOR, CardCol.KEYWORD_BITS, CardCol.ENCHANT_AMOUNT,
        )
    }
    rs = {
        c: layout.slot(Ent.RELIC, c)
        for c in (
            RelicCol.SEAT, RelicCol.ZONE, RelicCol.POS, RelicCol.RELIC_ID, RelicCol.COUNTER, RelicCol.STATUS,
        )
    }
    s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
    s_deck_cnt = layout.slot(Ent.SEAT, SeatCol.DECK_COUNT)
    s_draw_cnt = layout.slot(Ent.SEAT, SeatCol.DRAW_COUNT)

    # Find acting seat token row and existing unupgraded target_zone card rows for COUNT+1 shortcut
    seat_rows = [j for j in range(nt) if int(sample.types[j]) == int(Ent.SEAT) and int(sample.raw[j, s_seat]) == acting_seat]
    existing_card_row: dict[int, int] = {}
    for i in range(nt):
        if (
            int(sample.types[i]) == int(Ent.CARD)
            and int(sample.raw[i, cs[CardCol.SEAT]]) == acting_seat
            and int(sample.raw[i, cs[CardCol.ZONE]]) == target_zone
            and int(sample.raw[i, cs[CardCol.UPGRADE_LEVEL]]) == 0
        ):
            existing_card_row.setdefault(int(sample.raw[i, cs[CardCol.CARD_ID]]), i)

    # Pre-shifted rel template for inserting 1 token at index nt
    rel_shifted = sample.rel.copy()
    rel_shifted[rel_shifted >= nt] += 1
    rel_inserted = np.insert(rel_shifted, nt, np.array([-1, -1, -1], dtype=np.int16), axis=0)
    c0, c1, c2, c3 = sample.counts

    return {
        "nt": nt,
        "width": int(sample.raw.shape[1]),
        "acting_seat": acting_seat,
        "target_zone": target_zone,
        "cost_unmod": _lookup_vocab_id(vocab, "enum:CardCostColor", "Unmodified", 2),
        "rel_normal": _lookup_vocab_id(vocab, "enum:RelicStatus", "Normal", 2),
        "st_card_off": int(st_card_off),
        "st_card_rows": int(st_card_rows),
        "st_card_lv": int(st_card_lv),
        "st_relic_off": int(st_relic_off),
        "st_relic_rows": int(st_relic_rows),
        "d_cs": int(d_card["static"]),
        "d_cp": int(d_card["pile"]),
        "d_cg": int(d_card["group"]),
        "d_rs": int(d_relic["static"]),
        "cs": cs,
        "rs": rs,
        "s_deck_cnt": s_deck_cnt,
        "s_draw_cnt": s_draw_cnt,
        "seat_rows": seat_rows,
        "existing_card_row": existing_card_row,
        "rel_inserted": rel_inserted,
        "counts_plus1": (c0 + 1, c1, c2, c3),
    }


def _make_add_card_sample(base_s: Sample, entry: dict[str, Any], h: dict[str, Any]) -> Sample:
    cid = int(entry["id"])
    cs = h["cs"]
    exist_idx = h["existing_card_row"].get(cid)
    if exist_idx is not None:
        raw = base_s.raw.copy()
        raw[exist_idx, cs[CardCol.COUNT]] = int(raw[exist_idx, cs[CardCol.COUNT]]) + 1
        for j in h["seat_rows"]:
            raw[j, h["s_deck_cnt"]] = int(raw[j, h["s_deck_cnt"]]) + 1
            if h["target_zone"] == int(Zone.DRAW) and int(raw[j, h["s_draw_cnt"]]) >= 0:
                raw[j, h["s_draw_cnt"]] = int(raw[j, h["s_draw_cnt"]]) + 1
        return Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)

    nt = h["nt"]
    nr = np.zeros(h["width"], dtype=np.int16)
    nr[cs[CardCol.ZONE]] = h["target_zone"]
    nr[cs[CardCol.SEAT]] = h["acting_seat"]
    nr[cs[CardCol.POS]] = -1
    nr[cs[CardCol.CARD_ID]] = cid
    nr[h["d_cs"]] = h["st_card_off"] + cid * h["st_card_lv"] if cid < h["st_card_rows"] else 0
    nr[h["d_cp"]] = 0
    nr[h["d_cg"]] = -1
    nr[cs[CardCol.COUNT]] = 1
    nr[cs[CardCol.UPGRADE_LEVEL]] = 0
    nr[cs[CardCol.ENERGY_COST]] = entry["energy_cost"]
    nr[cs[CardCol.ENERGY_COST_COLOR]] = h["cost_unmod"]
    nr[cs[CardCol.COST_FLAGS]] = entry["cost_flags"]
    nr[cs[CardCol.STAR_COST]] = entry["star_cost"]
    nr[cs[CardCol.STAR_COST_COLOR]] = h["cost_unmod"] if entry["has_star"] else 0
    nr[cs[CardCol.KEYWORD_BITS]] = entry["kw_bits"]
    nr[cs[CardCol.ENCHANT_AMOUNT]] = -1

    types = np.insert(base_s.types, nt, int(Ent.CARD))
    raw = np.insert(base_s.raw, nt, nr, axis=0)
    for j in h["seat_rows"]:
        raw[j, h["s_deck_cnt"]] = int(raw[j, h["s_deck_cnt"]]) + 1
        if h["target_zone"] == int(Zone.DRAW) and int(raw[j, h["s_draw_cnt"]]) >= 0:
            raw[j, h["s_draw_cnt"]] = int(raw[j, h["s_draw_cnt"]]) + 1
    return Sample(types, raw, h["rel_inserted"], base_s.edges, base_s.cond, h["counts_plus1"], base_s.history, base_s.ban_cards)


def _make_add_relic_sample(base_s: Sample, entry: dict[str, Any], owned_relic_count: int, h: dict[str, Any]) -> Sample:
    rid = int(entry["id"])
    rs = h["rs"]
    nt = h["nt"]
    nr = np.zeros(h["width"], dtype=np.int16)
    nr[rs[RelicCol.SEAT]] = h["acting_seat"]
    nr[rs[RelicCol.ZONE]] = int(ItemZone.OWNED)
    nr[rs[RelicCol.POS]] = min(30, owned_relic_count)
    nr[rs[RelicCol.RELIC_ID]] = rid
    nr[h["d_rs"]] = h["st_relic_off"] + rid if rid < h["st_relic_rows"] else 0
    nr[rs[RelicCol.COUNTER]] = -1
    nr[rs[RelicCol.STATUS]] = h["rel_normal"]

    types = np.insert(base_s.types, nt, int(Ent.RELIC))
    raw = np.insert(base_s.raw, nt, nr, axis=0)
    return Sample(types, raw, h["rel_inserted"], base_s.edges, base_s.cond, h["counts_plus1"], base_s.history, base_s.ban_cards)


def _drop_sample_tokens(base_s: Sample, drop_toks: set[int]) -> Sample:
    """Remove token indices in drop_toks (and their owned kids/vars) cleanly, remapping rel & edges."""
    if not drop_toks:
        return base_s
    c0, c1, c2, c3 = base_s.counts
    M = int(base_s.types.shape[0])
    keep = np.ones(M, dtype=np.bool_)
    for idx in drop_toks:
        if 0 <= idx < c0:
            keep[idx] = False
    for k in range(c0, c0 + c1):
        own = int(base_s.rel[k, 0])
        if own in drop_toks:
            keep[k] = False
    for v in range(c0 + c1, c0 + c1 + c2):
        own = int(base_s.rel[v, 0])
        if 0 <= own < M and not keep[own]:
            keep[v] = False
    if bool(keep.all()):
        return base_s

    old_to_new = np.full(M, -1, dtype=np.int16)
    old_to_new[keep] = np.arange(int(keep.sum()), dtype=np.int16)

    rel_kept = base_s.rel[keep]
    new_rel = np.where(rel_kept >= 0, old_to_new[np.clip(rel_kept, 0, M - 1)], np.int16(-1)).astype(np.int16)

    edges = base_s.edges
    if edges.shape[0] > 0:
        e0 = old_to_new[np.clip(edges[:, 0], 0, M - 1)]
        e1 = old_to_new[np.clip(edges[:, 1], 0, M - 1)]
        e_ok = (e0 >= 0) & (e1 >= 0)
        new_edges = np.stack([e0[e_ok], e1[e_ok], edges[e_ok, 2]], axis=1).astype(np.int16)
    else:
        new_edges = edges.copy()

    nc0 = int(keep[:c0].sum())
    nc1 = int(keep[c0 : c0 + c1].sum())
    nc2 = int(keep[c0 + c1 : c0 + c1 + c2].sum())
    nc3 = int(keep[c0 + c1 + c2 :].sum())
    return Sample(
        base_s.types[keep].copy(),
        base_s.raw[keep].copy(),
        new_rel,
        new_edges,
        base_s.cond.copy(),
        (nc0, nc1, nc2, nc3),
        base_s.history.copy(),
        base_s.ban_cards,
    )


def _sample_adjust_seat(base_s: Sample, layout: Any, acting_seat: int, col: SeatCol, new_val: int) -> Sample:
    s_seat = _safe_slot(layout, Ent.SEAT, SeatCol.SEAT)
    s_col = _safe_slot(layout, Ent.SEAT, col)
    if s_seat < 0 or s_col < 0:
        return base_s
    raw = base_s.raw.copy()
    nt = int(base_s.n_tokens)
    for j in range(nt):
        if int(base_s.types[j]) == int(Ent.SEAT) and int(raw[j, s_seat]) == acting_seat:
            raw[j, s_col] = max(-1, min(32000, int(new_val)))
    return Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)


def _sample_add_card_raw(base_s: Sample, card_raw_row: np.ndarray, layout: Any, acting_seat: int, *, inc_deck: bool = True) -> Sample:
    c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
    c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
    c_pos = layout.slot(Ent.CARD, CardCol.POS)
    c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
    c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
    c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
    c_enc = layout.slot(Ent.CARD, CardCol.ENCHANT_ID)
    s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
    s_dc = layout.slot(Ent.SEAT, SeatCol.DECK_COUNT)
    d_card = layout.derived_slot[Ent.CARD]

    cid = int(card_raw_row[c_id])
    upg = int(card_raw_row[c_upg])
    enc = int(card_raw_row[c_enc])
    nt = int(base_s.n_tokens)

    for i in range(nt):
        if (
            int(base_s.types[i]) == int(Ent.CARD)
            and int(base_s.raw[i, c_seat]) == acting_seat
            and int(base_s.raw[i, c_zone]) == int(Zone.DECK)
            and int(base_s.raw[i, c_id]) == cid
            and int(base_s.raw[i, c_upg]) == upg
            and int(base_s.raw[i, c_enc]) == enc
        ):
            raw = base_s.raw.copy()
            raw[i, c_cnt] = int(raw[i, c_cnt]) + 1
            if inc_deck:
                for j in range(nt):
                    if int(base_s.types[j]) == int(Ent.SEAT) and int(raw[j, s_seat]) == acting_seat:
                        raw[j, s_dc] = int(raw[j, s_dc]) + 1
            return Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)

    nr = card_raw_row.copy()
    nr[c_zone] = int(Zone.DECK)
    nr[c_seat] = acting_seat
    nr[c_pos] = -1
    nr[c_cnt] = 1
    nr[int(d_card["pile"])] = 0
    nr[int(d_card["group"])] = -1

    types = np.insert(base_s.types, nt, int(Ent.CARD))
    raw = np.insert(base_s.raw, nt, nr, axis=0)
    if inc_deck:
        for j in range(nt):
            if int(types[j]) == int(Ent.SEAT) and int(raw[j, s_seat]) == acting_seat:
                raw[j, s_dc] = int(raw[j, s_dc]) + 1
    rel = base_s.rel.copy()
    rel[rel >= nt] += 1
    rel = np.insert(rel, nt, np.array([-1, -1, -1], dtype=np.int16), axis=0)
    c0, c1, c2, c3 = base_s.counts
    return Sample(types, raw, rel, base_s.edges, base_s.cond, (c0 + 1, c1, c2, c3), base_s.history, base_s.ban_cards)


def _sample_remove_deck_card(base_s: Sample, cid: int, upg: int, layout: Any, acting_seat: int) -> Sample | None:
    c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
    c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
    c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
    c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
    c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
    s_seat = layout.slot(Ent.SEAT, SeatCol.SEAT)
    s_dc = layout.slot(Ent.SEAT, SeatCol.DECK_COUNT)
    nt = int(base_s.n_tokens)

    target_i = -1
    for i in range(nt):
        if (
            int(base_s.types[i]) == int(Ent.CARD)
            and int(base_s.raw[i, c_seat]) == acting_seat
            and int(base_s.raw[i, c_zone]) == int(Zone.DECK)
            and int(base_s.raw[i, c_id]) == cid
            and int(base_s.raw[i, c_upg]) == upg
        ):
            target_i = i
            break
    if target_i < 0:
        return None
    cnt = int(base_s.raw[target_i, c_cnt])
    if cnt > 1:
        raw = base_s.raw.copy()
        raw[target_i, c_cnt] = cnt - 1
        for j in range(nt):
            if int(base_s.types[j]) == int(Ent.SEAT) and int(raw[j, s_seat]) == acting_seat and int(raw[j, s_dc]) > 0:
                raw[j, s_dc] = int(raw[j, s_dc]) - 1
        return Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)
    s2 = _drop_sample_tokens(base_s, {target_i})
    raw2 = s2.raw.copy()
    for j in range(int(s2.n_tokens)):
        if int(s2.types[j]) == int(Ent.SEAT) and int(raw2[j, s_seat]) == acting_seat and int(raw2[j, s_dc]) > 0:
            raw2[j, s_dc] = int(raw2[j, s_dc]) - 1
    return Sample(s2.types, raw2, s2.rel, s2.edges, s2.cond, s2.counts, s2.history, s2.ban_cards)


def _sample_upgrade_deck_card(base_s: Sample, cid: int, upg: int, layout: Any, acting_seat: int) -> Sample | None:
    c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
    c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
    c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
    c_cnt = layout.slot(Ent.CARD, CardCol.COUNT)
    c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
    d_cs = int(layout.derived_slot[Ent.CARD]["static"])
    st_off, st_rows, st_lv = layout.static["card"]
    nt = int(base_s.n_tokens)

    target_i = -1
    for i in range(nt):
        if (
            int(base_s.types[i]) == int(Ent.CARD)
            and int(base_s.raw[i, c_seat]) == acting_seat
            and int(base_s.raw[i, c_zone]) == int(Zone.DECK)
            and int(base_s.raw[i, c_id]) == cid
            and int(base_s.raw[i, c_upg]) == upg
        ):
            target_i = i
            break
    if target_i < 0:
        return None
    new_upg = upg + 1
    new_st = int(st_off) + cid * int(st_lv) + min(new_upg, int(st_lv) - 1) if cid < int(st_rows) else 0
    cnt = int(base_s.raw[target_i, c_cnt])
    if cnt <= 1:
        raw = base_s.raw.copy()
        raw[target_i, c_upg] = new_upg
        raw[target_i, d_cs] = new_st
        return Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)
    raw = base_s.raw.copy()
    raw[target_i, c_cnt] = cnt - 1
    up_row = base_s.raw[target_i].copy()
    up_row[c_upg] = new_upg
    up_row[d_cs] = new_st
    up_row[c_cnt] = 1
    s_dec = Sample(base_s.types, raw, base_s.rel, base_s.edges, base_s.cond, base_s.counts, base_s.history, base_s.ban_cards)
    return _sample_add_card_raw(s_dec, up_row, layout, acting_seat, inc_deck=False)


def _compute_option_pwins(
    frame: Frame,
    sample: Sample,
    model: Any,
    actions_decoded: Sequence[dict[str, Any]],
    bf16_enabled: bool,
) -> dict[int, float]:
    """Simulate post-choice state for each evaluable macro option and return {action_row: P(Win)}.

    Supported exact macro screens: CARD_REWARD, CARD_SELECT (removal/upgrade/choose), REST (heal/smith),
    SHOP (buy card/relic/potion, card removal, leave), REWARD/TREASURE (relic/gold/proceed).
    Combat/Map/Event return {} (honest: never fake win rates for unsimulated combat/event RNG).
    """
    gv = frame.gvals
    kind = int(gv[int(G.KIND)])
    if kind not in (int(Kind.CARD_REWARD), int(Kind.CARD_SELECT), int(Kind.REST), int(Kind.SHOP), int(Kind.REWARD), int(Kind.TREASURE)):
        return {}
    if int(gv[int(G.IN_COMBAT)]) != 0:
        return {}

    layout = model.tok.layout
    vocab = model.vocab
    net = model.net
    tok = model.tok
    acting_seat = int(gv[int(G.ACTING_SEAT)])
    if acting_seat < 0:
        acting_seat = 0

    actions_tbl = frame.tables[int(Table.ACTIONS)]
    if actions_tbl is None:
        return {}
    nt = int(sample.n_tokens)

    # Map table row -> token index in sample
    ent_to_toks: dict[int, list[int]] = {}
    for i in range(nt):
        ent_to_toks.setdefault(int(sample.types[i]), []).append(i)
    card_toks = ent_to_toks.get(int(Ent.CARD), [])
    relic_toks = ent_to_toks.get(int(Ent.RELIC), [])
    potion_toks = ent_to_toks.get(int(Ent.POTION), [])
    opt_toks = ent_to_toks.get(int(Ent.OPTION), [])

    c_zone_s = layout.slot(Ent.CARD, CardCol.ZONE)
    c_seat_s = layout.slot(Ent.CARD, CardCol.SEAT)
    c_id_s = layout.slot(Ent.CARD, CardCol.CARD_ID)
    c_upg_s = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
    r_zone_s = layout.slot(Ent.RELIC, RelicCol.ZONE)
    r_pos_s = layout.slot(Ent.RELIC, RelicCol.POS)
    r_status_s = layout.slot(Ent.RELIC, RelicCol.STATUS)
    p_zone_s = layout.slot(Ent.POTION, PotionCol.ZONE)
    s_seat_s = layout.slot(Ent.SEAT, SeatCol.SEAT)
    s_hp_s = layout.slot(Ent.SEAT, SeatCol.HP)
    s_maxhp_s = layout.slot(Ent.SEAT, SeatCol.MAX_HP)
    s_gold_s = layout.slot(Ent.SEAT, SeatCol.GOLD)

    cur_hp, cur_max_hp, cur_gold = 0, 0, 0
    for j in ent_to_toks.get(int(Ent.SEAT), []):
        if int(sample.raw[j, s_seat_s]) == acting_seat:
            cur_hp = int(sample.raw[j, s_hp_s])
            cur_max_hp = int(sample.raw[j, s_maxhp_s])
            cur_gold = int(sample.raw[j, s_gold_s])
            break

    n_owned_relics = sum(1 for i in relic_toks if int(sample.raw[i, r_zone_s]) == int(ItemZone.OWNED))
    rel_normal = _lookup_vocab_id(vocab, "enum:RelicStatus", "Normal", 2)

    # Evaluate top 6 non-banned options
    cand_acts = [a for a in actions_decoded if not a.get("banned")][:6]
    # Each entry: (action_row, [Sample, ...]) -> we take max P(Win) over sub-samples (1 for direct choices; N for Smith/CardRemoval)
    eval_groups: list[tuple[int, list[Sample]]] = []

    if kind == int(Kind.CARD_REWARD):
        offer_toks = {i for i in card_toks if int(sample.raw[i, c_zone_s]) == int(Zone.OFFER)}
        s_clean = _drop_sample_tokens(sample, offer_toks | set(opt_toks))
        opts_tbl = frame.tables[int(Table.OPTIONS)]
        for a in cand_acts:
            r = int(a["row"])
            if r < 0 or r >= actions_tbl.shape[0]:
                continue
            ar = actions_tbl[r]
            verb = int(ar[int(ActionCol.VERB)])
            src_t = int(ar[int(ActionCol.SRC_TABLE)])
            src_r = int(ar[int(ActionCol.SRC_ROW)])
            if verb == int(Verb.PICK_OFFER_CARD) and src_t == int(Table.CARDS) and 0 <= src_r < len(card_toks):
                card_raw = sample.raw[card_toks[src_r]]
                eval_groups.append((r, [_sample_add_card_raw(s_clean, card_raw, layout, acting_seat)]))
            elif verb in (int(Verb.SKIP), int(Verb.PROCEED), int(Verb.CANCEL)):
                eval_groups.append((r, [s_clean]))
            elif verb == int(Verb.CHOOSE_OPTION) and src_t == int(Table.OPTIONS) and opts_tbl is not None and 0 <= src_r < opts_tbl.shape[0]:
                okind = int(opts_tbl[src_r, int(OptionCol.KIND)])
                key_id = int(opts_tbl[src_r, int(OptionCol.KEY_ID)])
                if okind == int(OptionKind.CARD_REWARD_ALT):
                    alt_k = _vocab_name(vocab, "card_reward_alt", key_id).upper()
                    if "SKIP" in alt_k or str(a.get("label", "")).startswith("跳过"):
                        eval_groups.append((r, [s_clean]))
            elif str(a.get("label", "")) == "跳过":
                eval_groups.append((r, [s_clean]))

    elif kind == int(Kind.CARD_SELECT):
        sub = int(gv[int(G.KIND_SUB)])
        choice_toks = {i for i in card_toks if int(sample.raw[i, c_zone_s]) in (int(Zone.CHOICE), int(Zone.OFFER), int(Zone.PREVIEW))}
        s_clean = _drop_sample_tokens(sample, choice_toks | set(opt_toks))
        if sub in (int(CardSelectSub.DECK_REMOVAL), int(CardSelectSub.DECK_UPGRADE), int(CardSelectSub.CHOOSE_A_CARD)):
            for a in cand_acts:
                r = int(a["row"])
                if r < 0 or r >= actions_tbl.shape[0]:
                    continue
                ar = actions_tbl[r]
                verb = int(ar[int(ActionCol.VERB)])
                src_t = int(ar[int(ActionCol.SRC_TABLE)])
                src_r = int(ar[int(ActionCol.SRC_ROW)])
                if verb == int(Verb.SELECT_CARD) and src_t == int(Table.CARDS) and 0 <= src_r < len(card_toks):
                    cr = sample.raw[card_toks[src_r]]
                    cid, upg = int(cr[c_id_s]), int(cr[c_upg_s])
                    if sub == int(CardSelectSub.DECK_REMOVAL):
                        sm = _sample_remove_deck_card(s_clean, cid, upg, layout, acting_seat)
                        if sm is not None:
                            eval_groups.append((r, [sm]))
                    elif sub == int(CardSelectSub.DECK_UPGRADE):
                        sm = _sample_upgrade_deck_card(s_clean, cid, upg, layout, acting_seat)
                        if sm is not None:
                            eval_groups.append((r, [sm]))
                    elif sub == int(CardSelectSub.CHOOSE_A_CARD):
                        eval_groups.append((r, [_sample_add_card_raw(s_clean, cr, layout, acting_seat)]))
                elif verb in (int(Verb.SKIP), int(Verb.CANCEL), int(Verb.CONFIRM_SELECTION), int(Verb.PROCEED)):
                    eval_groups.append((r, [s_clean]))

    elif kind == int(Kind.REST):
        s_clean = _drop_sample_tokens(sample, set(opt_toks))
        opts_tbl = frame.tables[int(Table.OPTIONS)]
        for a in cand_acts:
            r = int(a["row"])
            if r < 0 or r >= actions_tbl.shape[0]:
                continue
            ar = actions_tbl[r]
            verb = int(ar[int(ActionCol.VERB)])
            src_t = int(ar[int(ActionCol.SRC_TABLE)])
            src_r = int(ar[int(ActionCol.SRC_ROW)])
            if verb in (int(Verb.PROCEED), int(Verb.SKIP)):
                eval_groups.append((r, [s_clean]))
            elif verb == int(Verb.CHOOSE_OPTION) and src_t == int(Table.OPTIONS) and opts_tbl is not None and 0 <= src_r < opts_tbl.shape[0]:
                key_id = int(opts_tbl[src_r, int(OptionCol.KEY_ID)])
                key_nm = _vocab_name(vocab, "rest_option", key_id).upper()
                if key_nm.endswith("HEAL") or key_nm.endswith("REST"):
                    heal_amt = int(round(cur_max_hp * 0.30)) if cur_max_hp > 0 else 0
                    new_hp = min(cur_max_hp, cur_hp + heal_amt) if cur_max_hp > 0 else cur_hp
                    eval_groups.append((r, [_sample_adjust_seat(s_clean, layout, acting_seat, SeatCol.HP, new_hp)]))
                elif key_nm.endswith("SMITH"):
                    # Evaluate upgrading up to 10 distinct unupgraded deck cards and take max P(Win)
                    seen_c: set[tuple[int, int]] = set()
                    smith_samps: list[Sample] = []
                    for ci in range(int(s_clean.n_tokens)):
                        if (
                            int(s_clean.types[ci]) == int(Ent.CARD)
                            and int(s_clean.raw[ci, c_seat_s]) == acting_seat
                            and int(s_clean.raw[ci, c_zone_s]) == int(Zone.DECK)
                            and int(s_clean.raw[ci, c_upg_s]) == 0
                        ):
                            cid = int(s_clean.raw[ci, c_id_s])
                            if (cid, 0) in seen_c:
                                continue
                            seen_c.add((cid, 0))
                            sm = _sample_upgrade_deck_card(s_clean, cid, 0, layout, acting_seat)
                            if sm is not None:
                                smith_samps.append(sm)
                            if len(smith_samps) >= 10:
                                break
                    if smith_samps:
                        eval_groups.append((r, smith_samps))

    elif kind == int(Kind.SHOP):
        opts_tbl = frame.tables[int(Table.OPTIONS)]
        shop_toks = (
            set(opt_toks)
            | {i for i in card_toks if int(sample.raw[i, c_zone_s]) == int(Zone.OFFER)}
            | {i for i in relic_toks if int(sample.raw[i, r_zone_s]) == int(ItemZone.SHOP)}
            | {i for i in potion_toks if int(sample.raw[i, p_zone_s]) == int(ItemZone.SHOP)}
        )
        s_leave = _drop_sample_tokens(sample, shop_toks)
        for a in cand_acts:
            r = int(a["row"])
            if r < 0 or r >= actions_tbl.shape[0]:
                continue
            ar = actions_tbl[r]
            verb = int(ar[int(ActionCol.VERB)])
            src_t = int(ar[int(ActionCol.SRC_TABLE)])
            src_r = int(ar[int(ActionCol.SRC_ROW)])
            if verb in (int(Verb.PROCEED), int(Verb.SKIP)):
                eval_groups.append((r, [s_leave]))
            elif verb == int(Verb.CHOOSE_OPTION) and src_t == int(Table.OPTIONS) and opts_tbl is not None and 0 <= src_r < opts_tbl.shape[0]:
                orow = opts_tbl[src_r]
                price = max(0, int(orow[int(OptionCol.PRICE)]))
                new_gold = max(0, cur_gold - price)
                ref_t = int(orow[int(OptionCol.REF_TABLE)])
                ref_r = int(orow[int(OptionCol.REF_ROW)])
                key_id = int(orow[int(OptionCol.KEY_ID)])
                key_nm = _vocab_name(vocab, "shop_section", key_id).upper()
                opt_tok_i = opt_toks[src_r] if 0 <= src_r < len(opt_toks) else -1

                if ref_t == int(Table.CARDS) and 0 <= ref_r < len(card_toks):
                    cr = sample.raw[card_toks[ref_r]]
                    drops = {t for t in (opt_tok_i, card_toks[ref_r]) if t >= 0}
                    s_b = _drop_sample_tokens(sample, drops)
                    s_b = _sample_adjust_seat(s_b, layout, acting_seat, SeatCol.GOLD, new_gold)
                    eval_groups.append((r, [_sample_add_card_raw(s_b, cr, layout, acting_seat)]))
                elif ref_t == int(Table.RELICS) and 0 <= ref_r < len(relic_toks):
                    rt_i = relic_toks[ref_r]
                    raw_b = sample.raw.copy()
                    raw_b[rt_i, r_zone_s] = int(ItemZone.OWNED)
                    raw_b[rt_i, r_pos_s] = min(30, n_owned_relics)
                    raw_b[rt_i, r_status_s] = rel_normal
                    s_b = Sample(sample.types, raw_b, sample.rel, sample.edges, sample.cond, sample.counts, sample.history, sample.ban_cards)
                    if opt_tok_i >= 0:
                        s_b = _drop_sample_tokens(s_b, {opt_tok_i})
                    s_b = _sample_adjust_seat(s_b, layout, acting_seat, SeatCol.GOLD, new_gold)
                    eval_groups.append((r, [s_b]))
                elif ref_t == int(Table.POTIONS) and 0 <= ref_r < len(potion_toks):
                    pt_i = potion_toks[ref_r]
                    raw_b = sample.raw.copy()
                    raw_b[pt_i, p_zone_s] = int(ItemZone.OWNED)
                    s_b = Sample(sample.types, raw_b, sample.rel, sample.edges, sample.cond, sample.counts, sample.history, sample.ban_cards)
                    if opt_tok_i >= 0:
                        s_b = _drop_sample_tokens(s_b, {opt_tok_i})
                    s_b = _sample_adjust_seat(s_b, layout, acting_seat, SeatCol.GOLD, new_gold)
                    eval_groups.append((r, [s_b]))
                elif "REMOVAL" in key_nm or "REMOVE" in key_nm:
                    s_b = _drop_sample_tokens(sample, {opt_tok_i}) if opt_tok_i >= 0 else sample
                    s_b = _sample_adjust_seat(s_b, layout, acting_seat, SeatCol.GOLD, new_gold)
                    # Evaluate removing up to 6 distinct deck cards (prioritizing Strikes/Defends/Curses) and take max P(Win)
                    rm_cands: list[tuple[int, int, int]] = []
                    seen_rm: set[tuple[int, int]] = set()
                    for ci in range(int(s_b.n_tokens)):
                        if (
                            int(s_b.types[ci]) == int(Ent.CARD)
                            and int(s_b.raw[ci, c_seat_s]) == acting_seat
                            and int(s_b.raw[ci, c_zone_s]) == int(Zone.DECK)
                        ):
                            cid = int(s_b.raw[ci, c_id_s])
                            upg = int(s_b.raw[ci, c_upg_s])
                            if (cid, upg) in seen_rm:
                                continue
                            seen_rm.add((cid, upg))
                            nm = _vocab_name(vocab, "card", cid).upper()
                            prio = 0 if ("CURSE" in nm or "STRIKE_" in nm or "DEFEND_" in nm) else 1
                            rm_cands.append((prio, cid, upg))
                    rm_cands.sort()
                    rm_samps = [sm for _, cid, upg in rm_cands[:6] if (sm := _sample_remove_deck_card(s_b, cid, upg, layout, acting_seat)) is not None]
                    if rm_samps:
                        eval_groups.append((r, rm_samps))

    elif kind in (int(Kind.REWARD), int(Kind.TREASURE)):
        opts_tbl = frame.tables[int(Table.OPTIONS)]
        s_clean = _drop_sample_tokens(sample, set(opt_toks))
        for a in cand_acts:
            r = int(a["row"])
            if r < 0 or r >= actions_tbl.shape[0]:
                continue
            ar = actions_tbl[r]
            verb = int(ar[int(ActionCol.VERB)])
            src_t = int(ar[int(ActionCol.SRC_TABLE)])
            src_r = int(ar[int(ActionCol.SRC_ROW)])
            if verb in (int(Verb.PROCEED), int(Verb.SKIP)):
                eval_groups.append((r, [s_clean]))
            elif verb == int(Verb.CHOOSE_OPTION) and src_t == int(Table.OPTIONS) and opts_tbl is not None and 0 <= src_r < opts_tbl.shape[0]:
                orow = opts_tbl[src_r]
                ref_t = int(orow[int(OptionCol.REF_TABLE)])
                ref_r = int(orow[int(OptionCol.REF_ROW)])
                amt = int(orow[int(OptionCol.AMOUNT)])
                opt_tok_i = opt_toks[src_r] if 0 <= src_r < len(opt_toks) else -1
                if ref_t == int(Table.RELICS) and 0 <= ref_r < len(relic_toks):
                    rt_i = relic_toks[ref_r]
                    raw_b = sample.raw.copy()
                    raw_b[rt_i, r_zone_s] = int(ItemZone.OWNED)
                    raw_b[rt_i, r_pos_s] = min(30, n_owned_relics)
                    raw_b[rt_i, r_status_s] = rel_normal
                    s_b = Sample(sample.types, raw_b, sample.rel, sample.edges, sample.cond, sample.counts, sample.history, sample.ban_cards)
                    if opt_tok_i >= 0:
                        s_b = _drop_sample_tokens(s_b, {opt_tok_i})
                    eval_groups.append((r, [s_b]))
                elif amt > 0:
                    s_b = _drop_sample_tokens(sample, {opt_tok_i}) if opt_tok_i >= 0 else sample
                    s_b = _sample_adjust_seat(s_b, layout, acting_seat, SeatCol.GOLD, cur_gold + amt)
                    eval_groups.append((r, [s_b]))

    if not eval_groups:
        return {}

    flat_samples: list[Sample] = []
    group_slices: list[tuple[int, int, int]] = []
    for act_r, samps in eval_groups:
        lo = len(flat_samples)
        flat_samples.extend(samps)
        group_slices.append((act_r, lo, len(flat_samples)))

    flat_pwins: list[float] = []
    try:
        model.raw_score_box[0] = None
        with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
            for i in range(0, len(flat_samples), 24):
                bt = batch_to(tok.collate(flat_samples[i : i + 24]), model.device)
                out_o = net(bt)
                flat_pwins.extend(torch.sigmoid(out_o["pwin_logit"]).float().cpu().tolist())
    except Exception as e:
        log.debug("xai_mod: _compute_option_pwins failed: %s", e)
        return {}
    finally:
        model.raw_score_box[0] = None

    out_map: dict[int, float] = {}
    for act_r, lo, hi in group_slices:
        vals = flat_pwins[lo:hi]
        if vals:
            out_map[act_r] = round(_safe_float(max(vals)), 4)
    return out_map


@dataclass
class _PendingJob:
    seq: int
    engine: Any
    model: Any
    frame: Frame
    sample: Sample
    dev_batch: dict[str, Tensor]
    resp: dict[str, Any]
    base_logits: np.ndarray
    base_pwin: float
    base_pwin_logit: float
    base_value: float
    val_dist_summary: dict[str, Any]
    actions_decoded: list[dict[str, Any]]
    meta: dict[str, Any]
    signals: list[dict[str, str]]
    bf16_enabled: bool
    need_wishlist: bool = False
    wishlist_cache_key: tuple[Any, ...] | None = None
    wishlist_deck_alias_key: tuple[Any, ...] | None = None
    has_deck_zone: bool = True
    owned_relics: tuple[int, ...] = ()
    owned_cards_by_id: dict[int, int] | None = None


_MODULE_SHORT_ZH: dict[str, str] = {
    "macro_obs_v1": "宏观规划（地图/选牌/火堆/商店）",
    "combat_tactical_v2": "战斗战术（留药/计数遗物/防自杀）",
    "pile_forecast_v1": "抽牌堆预测（鬼抽概率）",
    "tactical_mech": "基础战术与路线规划",
    "relic_mech": "遗物触发机制",
    "class_mech": "职业核心机制",
    "class_deck_mech": "卡组构筑协同",
    "fool_mech": "愚者箭矢/旋律机制",
    "defect_detail_v1": "机器人专精逻辑",
    "ironclad_control_v2": "铁甲专精逻辑",
    "silent_control_v2": "猎手专精逻辑",
    "regent_control_v2": "储君专精逻辑",
    "necro_control_v2": "亡灵专精逻辑",
    "fool_control_v1": "愚者专精逻辑",
    "orb_control_v1": "恐惧充能球逻辑",
}


def _short_action_name(lbl: str, *, keep_price: bool = True) -> str:
    s = lbl
    for pfx in ("打出 ", "抓取 ", "选择 ", "购买 ", "拾取 ", "拿取 ", "喝 ", "丢弃 ", "前往 "):
        if s.startswith(pfx):
            s = s[len(pfx):]
            break
    if s.startswith("[") and "] " in s:
        s = s.split("] ", 1)[1]
    if " → " in s:
        s = s.split(" → ", 1)[0]
    if not keep_price and s.endswith("G)") and " (" in s:
        s = s.rsplit(" (", 1)[0]
    return s.strip() or lbl


def _format_entity_cause(category: str, label: str, single_copy: bool) -> str:
    """Phrase each entity attribution cleanly without redundant '因为'."""
    if category == "幕终Boss":
        return f"幕终Boss「{label}」"
    if category == "地图":
        return "后续地图路线"
    if category == "敌人":
        return f"场上敌人「{label}」"
    if category == "遗物":
        return f"遗物「{label}」"
    if category == "药水":
        return f"药水「{label}」"
    if category == "充能球":
        return f"充能球「{label}」"
    if category == "手牌":
        return f"手牌「{label}」"
    if category in ("牌组", "抽牌堆", "弃牌堆"):
        if single_copy:
            return f"{category}「{label}」(单张影响)"
        return f"{category}「{label}」"
    return f"「{label}」"


def build_coach_view(snapshot: Mapping[str, Any] | None, alt_row: int | None = None) -> dict[str, Any]:
    """Translate raw SpireXAI numerical outputs into concrete, counterfactual plain-Chinese guidance."""
    if not snapshot:
        return {"has_data": False}

    meta = snapshot.get("meta", {})
    actions = list(snapshot.get("actions", []))
    vd = snapshot.get("value_dist", {})
    signals = list(snapshot.get("signals", []))
    entity_loo = list(snapshot.get("entity_loo", []))
    mod_ab = list(snapshot.get("module_ablation", []))
    base_logits = meta.get("base_logits", [])

    top1 = next((a for a in actions if not a.get("banned")), actions[0] if actions else None)
    alt = None
    if alt_row is not None and top1 is not None:
        alt = next((a for a in actions if a["row"] == alt_row and a["row"] != top1["row"]), None)
    if alt is None and top1 is not None:
        alt = next((a for a in actions if a["row"] != top1["row"] and not a.get("banned")), None)
        if alt is None:
            alt = next((a for a in actions if a["row"] != top1["row"]), None)

    base_margin = 0.0
    if top1 and alt and len(base_logits) > max(top1["row"], alt["row"]):
        base_margin = float(base_logits[top1["row"]] - base_logits[alt["row"]])

    a1_full = top1["label"] if top1 else ""
    a2_full = alt["label"] if alt else ""
    a1_s = _short_action_name(a1_full, keep_price=False) if top1 else ""
    a2_s = _short_action_name(a2_full, keep_price=False) if alt else ""

    # 1. Plain-Chinese headline with concrete option names AND exact total score gap
    if not top1:
        headline = "等待决策中…"
    elif not alt:
        headline = f"唯一操作：「{a1_full}」"
    else:
        if base_margin >= 2.2:
            gap_zh = f"压倒性更优 (总领先 +{base_margin:.2f})"
        elif base_margin >= 0.8:
            gap_zh = f"明显更优 (总领先 +{base_margin:.2f})"
        elif base_margin >= 0.25:
            gap_zh = f"略占优势 (总领先 +{base_margin:.2f})"
        else:
            gap_zh = f"几乎五五开 (差值 +{base_margin:.2f})"
        headline = f"推荐「{a1_full}」而非「{a2_full}」：{gap_zh}"

    # 2. Entity LOO ranked & translated with margin-calibrated phrasing
    ent_rows: list[dict[str, Any]] = []
    for e in entity_loo:
        logits = e.get("logits", [])
        d_margin = 0.0
        flips = False
        if top1 and alt and len(logits) > max(top1["row"], alt["row"]):
            m_masked = float(logits[top1["row"]] - logits[alt["row"]])
            d_margin = base_margin - m_masked
            flips = base_margin > 0.0 and m_masked < 0.0
        dpwin = float(e.get("delta_pwin", 0.0))

        cat = e.get("category", "")
        lbl = e.get("label", "")
        single_copy = bool(e.get("single_copy", False))
        cond_base = _format_entity_cause(cat, lbl, single_copy)
        cond_zh = cond_base

        if not alt:
            effect_zh = "当前仅有单一选项"
        elif flips:
            effect_zh = f"决定选「{a1_s}」(+{d_margin:.2f})！"
        elif d_margin >= 0.8:
            effect_zh = f"强力支持「{a1_s}」(+{d_margin:.2f})"
        elif d_margin >= 0.15:
            effect_zh = f"支持「{a1_s}」(+{d_margin:.2f})"
        elif d_margin >= 0.05:
            effect_zh = f"略支持「{a1_s}」(+{d_margin:.2f})"
        elif d_margin <= -0.6:
            neg = -d_margin
            tail = "，仍难翻盘" if base_margin >= 1.5 and neg < base_margin * 0.7 else ""
            effect_zh = f"给「{a2_s}」加分 (+{neg:.2f}{tail})"
        elif d_margin <= -0.15:
            effect_zh = f"略给「{a2_s}」加分 (+{-d_margin:.2f})"
        elif d_margin <= -0.05:
            effect_zh = f"微弱给「{a2_s}」加分 (+{-d_margin:.2f})"
        else:
            effect_zh = "对本次选择影响小"

        ent_rows.append({
            "category": cat,
            "label": lbl,
            "cond_zh": cond_zh,
            "cond_base": cond_base,
            "effect_zh": effect_zh,
            "d_margin": round(d_margin, 3),
            "flips": flips,
            "delta_pwin": round(dpwin, 4),
            "stance_zh": effect_zh,
            "pwin_zh": "",
        })
    ent_rows.sort(key=lambda x: (-int(x["flips"]), -abs(x["d_margin"])))

    # 3. White-box modules ranked & translated with margin-calibrated phrasing
    mod_rows: list[dict[str, Any]] = []
    for m in mod_ab:
        logits = m.get("logits", [])
        d_margin = 0.0
        flips = False
        if top1 and alt and len(logits) > max(top1["row"], alt["row"]):
            m_ab = float(logits[top1["row"]] - logits[alt["row"]])
            d_margin = base_margin - m_ab
            flips = base_margin > 0.0 and m_ab < 0.0
        short_name = _MODULE_SHORT_ZH.get(m.get("attr", ""), m.get("title", ""))
        cond_zh = f"「{short_name}」"
        if not alt:
            effect_zh = "无对比选项"
        elif flips:
            effect_zh = f"决定选「{a1_s}」(+{d_margin:.2f})！"
        elif d_margin >= 0.5:
            effect_zh = f"强力支持「{a1_s}」(+{d_margin:.2f})"
        elif d_margin >= 0.12:
            effect_zh = f"支持「{a1_s}」(+{d_margin:.2f})"
        elif d_margin <= -0.5:
            neg = -d_margin
            tail = "，未撼动结论" if base_margin >= 1.5 and neg < base_margin * 0.7 else ""
            effect_zh = f"给「{a2_s}」加分 (+{neg:.2f}{tail})"
        elif d_margin <= -0.12:
            effect_zh = f"略给「{a2_s}」加分 (+{-d_margin:.2f})"
        else:
            effect_zh = "影响很小"
        mod_rows.append({
            "attr": m.get("attr", ""),
            "short_name": short_name,
            "cond_zh": cond_zh,
            "effect_zh": effect_zh,
            "d_margin": round(d_margin, 3),
            "flips": flips,
            "delta_pwin": float(m.get("delta_pwin", 0.0)),
            "stance_zh": effect_zh,
        })
    mod_rows.sort(key=lambda x: (-int(x["flips"]), -abs(x["d_margin"])))

    # 4. Synthesize self-consistent Chinese coaching summary (never contradicts the headline!)
    status = snapshot.get("status", "ready")
    if status == "computing":
        reason_zh = "正在后台分析 AI 决策理由（约 0.5~1.5 秒）…"
    elif status == "combat_skipped":
        reason_zh = "已关闭「战斗中实时计算」，本次战斗跳过归因计算以保证流畅（可在顶部「设置」随时开启）。"
    elif not alt:
        reason_zh = f"当前界面只有「{a1_full}」这一项可选。"
    else:
        pos_ents = [e for e in ent_rows if e["d_margin"] >= 0.08][:2]
        neg_ents = [e for e in ent_rows if e["d_margin"] <= -0.15][:1]
        pos_mods = [m for m in mod_rows if m["d_margin"] >= 0.12][:1]
        flip_e = next((e for e in pos_ents if e["flips"]), None)
        parts: list[str] = []

        if flip_e is not None:
            parts.append(f"关键原因：{flip_e['cond_base']}，直接决定选「{a1_s}」而非「{a2_s}」")
            others = [e for e in pos_ents if e is not flip_e]
            if others:
                parts.append(f"{others[0]['cond_base']}也支持「{a1_s}」")
        elif base_margin >= 1.5 and (not pos_ents or pos_ents[0]["d_margin"] < base_margin * 0.45):
            # Baseline prior dominates — state that explicitly so red marginal bars never feel contradictory!
            base_line = f"「{a1_s}」本身基础优势很大"
            if pos_ents:
                es = "、".join(f"{e['category']}「{e['label']}」" for e in pos_ents)
                base_line += f"，且 {es} 进一步支持「{a1_s}」"
            parts.append(base_line)
        elif pos_ents:
            es = "、".join(f"{e['category']}「{e['label']}」" for e in pos_ents)
            parts.append(f"{es} 推动 AI 更推荐「{a1_s}」而非「{a2_s}」")

        if neg_ents:
            ne = neg_ents[0]
            neg_v = -ne["d_margin"]
            if base_margin >= 1.5 and neg_v < base_margin * 0.7:
                parts.append(f"虽然{ne['cond_base']}给「{a2_s}」加了点分 (+{neg_v:.2f})，但远不足以反超「{a1_s}」")
            else:
                parts.append(f"同时{ne['cond_base']}给「{a2_s}」加了一点分 (+{neg_v:.2f})")

        if pos_mods:
            pm = pos_mods[0]
            if pm["flips"]:
                parts.append(f"由「{pm['short_name']}」一票决定选「{a1_s}」")
            else:
                parts.append(f"「{pm['short_name']}」也在推高「{a1_s}」")

        reason_zh = "；".join(parts) + "。" if parts else f"「{a1_s}」在当前全局牌面下本身就比「{a2_s}」更稳，没有单一决定性卡牌或遗物。"

    # 5. Plain-Chinese 51-bin value distribution summary
    if vd.get("available"):
        p_high = float(vd.get("p_high", 0.0)) * 100.0
        p_low = float(vd.get("p_low", 0.0)) * 100.0
        rl = vd.get("risk_level", "medium")
        peaks = vd.get("peak_centers", [])
        if rl == "bimodal" and len(peaks) >= 2:
            lo_p, hi_p = min(peaks[0], peaks[1]), max(peaks[0], peaks[1])
            dist_zh = f"双峰分叉：局势两极分化（赢面峰值 {hi_p:+.2f} vs 暴毙低谷 {lo_p:+.2f}），非常吃关键操作！"
        elif p_low >= 65.0:
            dist_zh = f"危机承压：翻车风险很高（翻车 {p_low:.0f}% ｜ 稳赢 {p_high:.0f}%），优先保命/寻找翻盘点。"
        elif p_high >= 75.0 and rl == "low":
            dist_zh = f"稳操胜券：单峰高度集中于赢面区（稳赢 {p_high:.0f}% ｜ 翻车 {p_low:.0f}%）。"
        elif rl == "high":
            dist_zh = f"波动较大：胜负悬念大，不同发牌结果差异明显（稳赢 {p_high:.0f}% ｜ 翻车 {p_low:.0f}%）。"
        elif rl == "low":
            dist_zh = f"走势明确：局势高度确定（稳赢 {p_high:.0f}% ｜ 翻车 {p_low:.0f}%）。"
        elif p_high >= 60.0:
            dist_zh = f"整体占优：多数分支走向胜利（稳赢 {p_high:.0f}% ｜ 翻车 {p_low:.0f}%）。"
        else:
            dist_zh = f"局势胶着：风险与机会并存（稳赢 {p_high:.0f}% ｜ 翻车 {p_low:.0f}%）。"
    else:
        dist_zh = "当前模型未启用 51 桶分布价值头。"

    # Candidate alternatives for the in-game clickable comparison pills + per-option post-choice P(Win)
    raw_opt_pwins = snapshot.get("option_pwins") or {}
    opt_pwin_map: dict[int, float] = {}
    for k_r, v_p in raw_opt_pwins.items():
        try:
            opt_pwin_map[int(k_r)] = float(v_p)
        except (TypeError, ValueError):
            pass

    top1_opt_pwin = opt_pwin_map.get(int(top1["row"])) if top1 is not None else None
    alt_choices = []
    for a in actions:
        if top1 is not None and a["row"] != top1["row"] and not a.get("banned"):
            pw = opt_pwin_map.get(int(a["row"]))
            alt_choices.append({
                "row": a["row"],
                "rank": a["rank"],
                "label": a["label"],
                "short": _short_action_name(a["label"]),
                "prob": a["prob"],
                "opt_pwin": pw,
                "delta_vs_top1": round(pw - top1_opt_pwin, 4) if (pw is not None and top1_opt_pwin is not None) else None,
            })
            if len(alt_choices) >= 4:
                break
    has_option_pwins = (top1_opt_pwin is not None) or any(c["opt_pwin"] is not None for c in alt_choices)

    # 6. Format Add-One-In wishlist (top 3 cards & top 3 relics that boost P(Win) most)
    wl_raw = snapshot.get("wishlist") or {"status": "unavailable", "top_cards": [], "top_relics": []}
    wl_status = str(wl_raw.get("status", "unavailable"))
    wl_cards = list(wl_raw.get("top_cards") or [])[:3]
    wl_relics = list(wl_raw.get("top_relics") or [])[:3]

    def _fmt_wl_delta(d: float) -> str:
        pct = d * 100.0
        if pct >= 0.05:
            return f"+{pct:.1f}%"
        if pct > 0.0:
            return "+<0.1%"
        return "+0.0%"

    def _fmt_wl_line(items: list[dict[str, Any]], empty_msg: str) -> str:
        if not items:
            return empty_msg
        parts = []
        for idx, it in enumerate(items, start=1):
            nm = str(it.get("name", "?"))
            dp = _fmt_wl_delta(float(it.get("delta_pwin", 0.0)))
            parts.append(f"{idx}. {nm} ({dp})")
        return "  ".join(parts)

    base_pw = float(meta.get("pwin", 0.5))
    if wl_status == "disabled":
        cards_line = ""
        relics_line = ""
    elif wl_status == "computing":
        cards_line = "正在测算全卡池加一法…"
        relics_line = "正在测算全遗物加一法…"
    elif wl_status == "ready":
        empty_c = "当前卡组已接近满胜率，加牌提升很小" if base_pw >= 0.97 else "暂无显著提升胜率的卡牌"
        empty_r = "当前已接近满胜率，加遗物提升很小" if base_pw >= 0.97 else "暂无显著提升胜率的遗物"
        cards_line = _fmt_wl_line(wl_cards, empty_c)
        relics_line = _fmt_wl_line(wl_relics, empty_r)
    else:
        cards_line = "当前界面暂不支持加一法测算"
        relics_line = ""

    wishlist_view = {
        "status": wl_status,
        "basis_zh": str(wl_raw.get("basis_zh", "")),
        "elapsed_ms": float(wl_raw.get("elapsed_ms", 0.0)),
        "cards_line": cards_line,
        "relics_line": relics_line,
        "top_cards": wl_cards,
        "top_relics": wl_relics,
    }

    return {
        "has_data": True,
        "seq": snapshot.get("seq", 0),
        "status": status,
        "xai_ms": snapshot.get("xai_ms", 0.0),
        "meta": {
            "character_zh": meta.get("character_zh", ""),
            "act": meta.get("act", 1),
            "floor": meta.get("floor", 0),
            "kind_zh": meta.get("kind_zh", ""),
            "in_combat": bool(meta.get("in_combat", False)),
            "pwin": float(meta.get("pwin", 0.5)),
            "value": float(meta.get("value", 0.0)),
            "ux_guard_reason": meta.get("ux_guard_reason") or "",
        },
        "top1": top1,
        "top1_short": a1_s,
        "top1_opt_pwin": top1_opt_pwin,
        "has_option_pwins": has_option_pwins,
        "alt": alt,
        "alt_short": a2_s,
        "alt_choices": alt_choices,
        "base_margin": round(base_margin, 3),
        "headline": headline,
        "reason_zh": reason_zh,
        "dist_zh": dist_zh,
        "value_dist": vd,
        "signals": signals[:4],
        "top_entities": ent_rows[:6],
        "top_modules": mod_rows[:4],
        "wishlist": wishlist_view,
    }


class SpireXAIController:
    """Thread-safe async XAI worker + SSE broadcaster + state store."""

    def __init__(self, port: int = DEFAULT_XAI_PORT) -> None:
        self.port = port
        self._lock = threading.Lock()
        self._seq = 0
        self._history: collections.deque[dict[str, Any]] = collections.deque(maxlen=MAX_HISTORY)
        self._latest: dict[str, Any] | None = None
        self._loc_cache: dict[str, LocLookup] = {}
        self._pools_cache: dict[str, CatalogPools] = {}
        self._wishlist_cache: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
        self._last_deck_wishlist: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._job_lock = threading.Lock()
        self._pending_job: _PendingJob | None = None
        self._paused = False
        self._paused_last: dict[str, Any] | None = None
        self._last_raw_decision: dict[str, Any] | None = None
        self._settings_path = self._resolve_settings_path()
        self._settings: dict[str, bool] = self._load_settings()
        self._job_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="spire-xai-worker", daemon=True)
        self._worker.start()
        self._http_server: _ThreadedHTTPServer | None = None

    def _get_loc(self, vocab_dir: Path | None) -> LocLookup:
        key = str(vocab_dir) if vocab_dir is not None else ""
        loc = self._loc_cache.get(key)
        if loc is None:
            loc = LocLookup(vocab_dir)
            self._loc_cache[key] = loc
        return loc

    def _get_pools(self, vocab_dir: Path | None) -> CatalogPools:
        key = str(vocab_dir) if vocab_dir is not None else ""
        pools = self._pools_cache.get(key)
        if pools is None:
            pools = CatalogPools(vocab_dir)
            self._pools_cache[key] = pools
        return pools

    def _resolve_settings_path(self) -> Path:
        env = os.environ.get("SPIRE_XAI_CONFIG_PATH", "").strip()
        if env:
            return Path(env)
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "SpireAdvisorExplained" / "config.json"
        return Path.home() / ".spireadvisor_explained" / "config.json"

    def _load_settings(self) -> dict[str, bool]:
        cfg = dict(_DEFAULT_SETTINGS)
        try:
            if self._settings_path.is_file():
                raw = json.loads(self._settings_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k in _DEFAULT_SETTINGS:
                        if k in raw:
                            cfg[k] = bool(raw[k])
        except Exception as e:
            log.warning("xai_mod: failed to load settings from %s: %s", self._settings_path, e)
        return cfg

    def _save_settings(self, cfg: Mapping[str, bool]) -> None:
        try:
            self._settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._settings_path)
        except Exception as e:
            log.warning("xai_mod: failed to save settings to %s: %s", self._settings_path, e)

    def get_settings(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._settings)

    def update_settings(self, patch: Mapping[str, Any]) -> dict[str, bool]:
        recompute_needed = False
        replay: dict[str, Any] | None = None
        with self._lock:
            old = dict(self._settings)
            for k in _DEFAULT_SETTINGS:
                if k in patch:
                    self._settings[k] = bool(patch[k])
            new_cfg = dict(self._settings)
            # If user turned a compute feature from OFF -> ON, replay latest screen immediately
            for ck in ("combat_compute", "enable_wishlist", "enable_option_pwin", "enable_module_ablation"):
                if (not old.get(ck, True)) and new_cfg.get(ck, True):
                    recompute_needed = True
            # If user turned wishlist OFF, update latest snapshot immediately so UI reflects it
            if old.get("enable_wishlist", True) and not new_cfg.get("enable_wishlist", True):
                if self._latest is not None:
                    self._latest["wishlist"] = {"status": "disabled", "top_cards": [], "top_relics": []}
            if old.get("enable_option_pwin", True) and not new_cfg.get("enable_option_pwin", True):
                if self._latest is not None:
                    self._latest["option_pwins"] = {}
            if old.get("enable_module_ablation", True) and not new_cfg.get("enable_module_ablation", True):
                if self._latest is not None:
                    self._latest["module_ablation"] = []
        self._save_settings(new_cfg)
        if not new_cfg.get("pause_when_hidden", True) and self._paused:
            self.set_paused(False)
        if recompute_needed and not self._paused:
            with self._job_lock:
                replay = self._last_raw_decision
        if replay is not None:
            self._spawn_replay(replay)
        return new_cfg

    def _spawn_replay(self, replay: dict[str, Any]) -> None:
        def _do_replay(item: dict[str, Any]) -> None:
            try:
                if self._paused:
                    return
                model = item["model"]
                engine = item["engine"]
                if getattr(engine, "model", None) is not model:
                    return
                dev_batch = batch_to(model.tok.collate([item["sample"]]), model.device)
                self.on_decision(
                    engine=engine,
                    model=model,
                    frame=item["frame"],
                    sample=item["sample"],
                    dev_batch=dev_batch,
                    out=item["out"],
                    resp=item["resp"],
                    raw_logits=item["raw_logits"],
                    bf16_enabled=item["bf16_enabled"],
                )
            except Exception as e:
                log.debug("xai_mod replay skipped: %s", e)
        threading.Thread(target=_do_replay, args=(replay,), name="spire-xai-replay", daemon=True).start()

    def is_paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> bool:
        want = bool(paused)
        if want and not self._settings.get("pause_when_hidden", True):
            want = False
        replay: dict[str, Any] | None = None
        with self._job_lock:
            was = self._paused
            self._paused = want
            if want:
                self._pending_job = None
                self._job_event.clear()
            elif was and self._paused_last is not None:
                replay = self._paused_last
                self._paused_last = None
        if want != was:
            log.info("SpireXAI compute %s", "paused (panel collapsed/hidden)" if want else "resumed")
        if replay is not None:
            self._spawn_replay(replay)
        return self._paused

    def on_decision(
        self,
        *,
        engine: Any,
        model: Any,
        frame: Frame,
        sample: Sample,
        dev_batch: Mapping[str, Tensor],
        out: Mapping[str, Tensor],
        resp: Mapping[str, Any],
        raw_logits: np.ndarray,
        bf16_enabled: bool,
    ) -> None:
        """Called from AdvisorEngine.infer() right after forward pass. Must stay <2ms."""
        try:
            val_logits_t = out.get("value_logits")
            pwin_logit_t = out.get("pwin_logit")
            raw_decision_rec = {
                "engine": engine,
                "model": model,
                "frame": frame,
                "sample": sample,
                "out": {
                    "value_logits": val_logits_t.detach().cpu() if val_logits_t is not None else None,
                    "pwin_logit": pwin_logit_t.detach().cpu() if pwin_logit_t is not None else None,
                },
                "resp": dict(resp),
                "raw_logits": raw_logits.copy(),
                "bf16_enabled": bf16_enabled,
            }
            with self._job_lock:
                self._last_raw_decision = raw_decision_rec
                if self._paused:
                    self._paused_last = raw_decision_rec
                    return

            cfg = self.get_settings()
            vocab_dir = getattr(engine, "vocab_dir", None)
            loc = self._get_loc(vocab_dir)
            vocab = model.vocab

            val_logits = out.get("value_logits")
            val_centers = getattr(model.net, "val_centers", None) if getattr(model.net, "val_dist", None) is not None else None
            val_dist_summary = analyze_value_distribution(
                val_logits[0] if val_logits is not None else None,
                val_centers,
                _safe_float(resp.get("value", 0.0)),
            )

            actions_decoded: list[dict[str, Any]] = []
            for rank, act in enumerate(resp.get("actions", []), start=1):
                r = int(act["row"])
                actions_decoded.append({
                    "rank": rank,
                    "row": r,
                    "label": _decode_action_label(frame, vocab, loc, r),
                    "prob": round(_safe_float(act.get("prob", 0.0)), 4),
                    "logit": round(_safe_float(act.get("logit", 0.0)), 4),
                    "delta_logit": round(_safe_float(act.get("delta_logit", 0.0)), 4),
                    "banned": bool(act.get("banned", False)),
                })

            gv = frame.gvals
            kind_id = int(gv[int(G.KIND)])
            char_key = str(resp.get("frame_character") or resp.get("model_character") or "").upper()
            meta = {
                "timestamp": time.strftime("%H:%M:%S"),
                "kind_id": kind_id,
                "kind_zh": _KIND_ZH.get(kind_id, f"Kind {kind_id}"),
                "act": int(gv[int(G.ACT_INDEX)]) + 1,
                "floor": int(gv[int(G.TOTAL_FLOOR)]),
                "ascension": int(gv[int(G.ASCENSION)]),
                "in_combat": bool(gv[int(G.IN_COMBAT)]),
                "combat_round": int(gv[int(G.COMBAT_ROUND)]),
                "character": char_key,
                "character_zh": _CHAR_ZH.get(char_key, char_key or "未知"),
                "model_file": str(resp.get("model_file", "")),
                "pwin": round(_safe_float(resp.get("pwin", 0.5)), 4),
                "value": round(_safe_float(resp.get("value", 0.0)), 4),
                "floors_pred": round(_safe_float(resp.get("floors_pred", 0.0)), 2),
                "hp_pred": None if resp.get("hp_pred") is None else round(_safe_float(resp.get("hp_pred")), 4),
                "entropy": round(_safe_float(resp.get("entropy", 0.0)), 4),
                "entropy_norm": round(_safe_float(resp.get("entropy_norm", 0.0)), 4),
                "infer_ms": round(_safe_float(resp.get("infer_ms", 0.0)), 1),
                "ux_guard_event": resp.get("ux_guard_event"),
                "ux_guard_reason": resp.get("ux_guard_reason"),
                "n_actions": int(resp.get("n_actions", len(actions_decoded))),
                "base_logits": [round(_safe_float(v), 4) for v in raw_logits.tolist()],
            }
            signals = extract_situation_signals(frame, vocab, loc)
            pwin_val = _safe_float(resp.get("pwin", 0.5), 0.5)
            pwin_logit_t = out.get("pwin_logit")
            if pwin_logit_t is not None:
                base_pwin_logit = _safe_float(float(pwin_logit_t[0].float().cpu()), 0.0)
            else:
                p_clamped = min(max(pwin_val, 1e-6), 1.0 - 1e-6)
                base_pwin_logit = math.log(p_clamped / (1.0 - p_clamped))

            skip_combat = bool(meta["in_combat"]) and (not cfg.get("combat_compute", True))
            enable_wl = bool(cfg.get("enable_wishlist", True)) and (not skip_combat)

            # Lookup Add-One-In wishlist cache (instant on combat turns & unchanged deck/relics)
            has_deck_zone, deck_sig, relic_sig, owned_cards_by_id = _extract_deck_and_relic_sigs(
                frame, sample, model.tok.layout
            )
            model_file = meta["model_file"]
            act_num = meta["act"]
            floor_num = meta["floor"]
            deck_alias_key = (model_file, char_key, act_num, relic_sig)
            if has_deck_zone:
                wl_cache_key: tuple[Any, ...] = (model_file, char_key, act_num, "deck", deck_sig, relic_sig)
            else:
                wl_cache_key = (model_file, char_key, act_num, "combat", floor_num, relic_sig)

            cached_wl: dict[str, Any] | None = None
            need_wishlist = False
            if not cfg.get("enable_wishlist", True):
                init_wishlist: dict[str, Any] = {"status": "disabled", "top_cards": [], "top_relics": []}
            else:
                with self._lock:
                    if has_deck_zone:
                        cached_wl = self._wishlist_cache.get(wl_cache_key)
                    else:
                        # Prefer the exact master-deck wishlist from before entering this combat if relics/act unchanged
                        cached_wl = self._last_deck_wishlist.get(deck_alias_key) or self._wishlist_cache.get(wl_cache_key)
                    if cached_wl is None and char_key and enable_wl:
                        need_wishlist = True

                init_wishlist = (
                    dict(cached_wl)
                    if cached_wl is not None
                    else (
                        {"status": "computing", "top_cards": [], "top_relics": []}
                        if need_wishlist
                        else {"status": "unavailable", "top_cards": [], "top_relics": []}
                    )
                )

            with self._lock:
                self._seq += 1
                seq = self._seq
                if skip_combat:
                    init_status = "combat_skipped"
                elif len(actions_decoded) >= 2:
                    init_status = "computing"
                else:
                    init_status = "ready"
                snapshot: dict[str, Any] = {
                    "seq": seq,
                    "status": init_status,
                    "meta": meta,
                    "actions": actions_decoded,
                    "value_dist": val_dist_summary,
                    "signals": signals,
                    "entity_loo": [],
                    "module_ablation": [],
                    "option_pwins": {},
                    "wishlist": init_wishlist,
                    "xai_ms": 0.0,
                    "parity_diff": 0.0,
                }
                self._latest = snapshot
                self._history.appendleft(snapshot)


            # Queue background deep XAI unless skipped in combat
            if (not skip_combat) and len(actions_decoded) >= 1:
                cloned_batch = {
                    k: (v.detach().clone() if isinstance(v, Tensor) else v)
                    for k, v in dev_batch.items()
                }
                job = _PendingJob(
                    seq=seq,
                    engine=engine,
                    model=model,
                    frame=frame,
                    sample=sample,
                    dev_batch=cloned_batch,
                    resp=dict(resp),
                    base_logits=raw_logits.copy(),
                    base_pwin=pwin_val,
                    base_pwin_logit=base_pwin_logit,
                    base_value=_safe_float(resp.get("value", 0.0)),
                    val_dist_summary=val_dist_summary,
                    actions_decoded=actions_decoded,
                    meta=meta,
                    signals=signals,
                    bf16_enabled=bf16_enabled,
                    need_wishlist=need_wishlist,
                    wishlist_cache_key=wl_cache_key,
                    wishlist_deck_alias_key=deck_alias_key,
                    has_deck_zone=has_deck_zone,
                    owned_relics=relic_sig,
                    owned_cards_by_id=owned_cards_by_id,
                )
                with self._job_lock:
                    self._pending_job = job
                    self._job_event.set()
        except Exception as e:
            log.debug("xai_mod.on_decision error: %s", e)

    def _worker_loop(self) -> None:
        while True:
            self._job_event.wait()
            with self._job_lock:
                if self._paused:
                    self._pending_job = None
                    self._job_event.clear()
                    continue
                job = self._pending_job
                self._pending_job = None
                self._job_event.clear()
            if job is None:
                continue
            try:
                self._compute_deep_xai(job)
            except Exception as e:
                log.warning("xai_mod worker error: %s: %s", type(e).__name__, e)
                self._mark_done(job.seq, [], [], 0.0, 0.0, error=str(e))

    def _is_superseded(self, seq: int) -> bool:
        with self._job_lock:
            return self._paused or (self._pending_job is not None and self._pending_job.seq > seq)

    def _compute_deep_xai(self, job: _PendingJob) -> None:
        if self._is_superseded(job.seq):
            return
        t0 = time.perf_counter()
        engine = job.engine
        model = job.model
        net = model.net
        n_act = int(job.frame.n_actions)
        loc = self._get_loc(getattr(engine, "vocab_dir", None))

        # Protect the direct source/target tokens of Top-1 action from LOO? No — keeping them optional
        # actually reveals how much attending to other cards/relics/enemies matters; protect only GLOBAL/DECISION/SEAT
        T = int(job.dev_batch["tok_mask"].shape[1])
        groups, decrement_items = _build_entity_mask_groups(
            job.frame,
            job.sample,
            model.tok.layout,
            model.vocab,
            loc,
            min(T, job.sample.n_tokens),
            protected_tok_idxs=set(),
        )

        # Acquire engine lock cleanly for single-token batched Entity LOO
        entity_loo: list[dict[str, Any]] = []
        parity_diff = 0.0
        with engine.lock:
            if engine.model is not model:
                return
            model.raw_score_box[0] = None
            try:
                entity_loo, parity_diff = _run_entity_loo_batched(
                    net, job.dev_batch, groups, n_act, model.device, job.bf16_enabled
                )
            finally:
                model.raw_score_box[0] = None

        # Single-card decrement (COUNT: c -> c - 1) for multiset cards (e.g. Strike x4 -> Strike x3)
        for ditem in decrement_items:
            if self._is_superseded(job.seq):
                return
            with engine.lock:
                if engine.model is not model:
                    return
                res_one = _run_single_card_decrements(
                    net,
                    model.raw_score_box,
                    job.dev_batch,
                    model.tok.layout,
                    [ditem],
                    n_act,
                    model.device,
                    job.bf16_enabled,
                    job.base_pwin,
                    job.base_value,
                )
                entity_loo.extend(res_one)

        # Dedicated Act Boss LOO (masks G.BOSS_ENCOUNTER & SECOND_BOSS_ENCOUNTER)
        if not self._is_superseded(job.seq):
            with engine.lock:
                if engine.model is not model:
                    return
                boss_res = _run_boss_loo(
                    net,
                    model.raw_score_box,
                    job.frame,
                    model.vocab,
                    loc,
                    job.dev_batch,
                    model.tok.layout,
                    n_act,
                    model.device,
                    job.bf16_enabled,
                    job.base_pwin,
                    job.base_value,
                )
                if boss_res is not None:
                    entity_loo.append(boss_res)

        # In-distribution Future Map LOO (masks room types on upcoming rows > CUR_ROW only; skipped on Boss floor)
        if not self._is_superseded(job.seq):
            with engine.lock:
                if engine.model is not model:
                    return
                fmap_res = _run_future_map_loo(
                    net,
                    model.raw_score_box,
                    job.frame,
                    job.dev_batch,
                    model.tok.layout,
                    n_act,
                    model.device,
                    job.bf16_enabled,
                    job.base_pwin,
                    job.base_value,
                )
                if fmap_res is not None:
                    entity_loo.append(fmap_res)

        if self._is_superseded(job.seq):
            return

        # Acquire engine lock per-module (interleaves seamlessly with any incoming game frame!)
        module_ablation: list[dict[str, Any]] = []
        if self._settings.get("enable_module_ablation", True):
            active_mods = [
                (attr, title, desc)
                for attr, title, desc in _MODULE_SPECS
                if getattr(net, attr, None) is not None
            ]
        else:
            active_mods = []
        for attr, title, desc in active_mods:
            if self._is_superseded(job.seq) or (not self._settings.get("enable_module_ablation", True)):
                break
            with engine.lock:
                if engine.model is not model:
                    return
                orig_mod = getattr(net, attr, None)
                if orig_mod is None:
                    continue
                try:
                    setattr(net, attr, None)
                    model.raw_score_box[0] = None
                    with torch.inference_mode(), torch.autocast(
                        model.device.type, dtype=torch.bfloat16, enabled=job.bf16_enabled
                    ):
                        out_ab = net(job.dev_batch)
                        raw_t = model.raw_score_box[0]
                    ab_logits = (
                        raw_t.view(1, -1)[0, :n_act].float().cpu().numpy()
                        if raw_t is not None
                        else out_ab["logits"][0, :n_act].float().cpu().numpy()
                    )
                    ab_pwin = _safe_float(float(torch.sigmoid(out_ab["pwin_logit"][0]).float().cpu()), job.base_pwin)
                    ab_val = _safe_float(float(out_ab["value"][0].float().cpu()), job.base_value)
                    max_shift = float(np.max(np.abs(job.base_logits - ab_logits))) if n_act > 0 else 0.0
                    module_ablation.append({
                        "attr": attr,
                        "title": title,
                        "desc": desc,
                        "logits": [round(_safe_float(v), 4) for v in ab_logits.tolist()],
                        "delta_pwin": round(job.base_pwin - ab_pwin, 4),
                        "delta_value": round(job.base_value - ab_val, 4),
                        "max_shift": round(max_shift, 4),
                    })
                except Exception as e:
                    log.debug("xai_mod: ablate %s failed: %s", attr, e)
                finally:
                    setattr(net, attr, orig_mod)
                    model.raw_score_box[0] = None

        # Exact post-choice P(Win) for each evaluable macro option (Card Reward / Shop / Rest / Card Select / Reward)
        option_pwins: dict[int, float] = {}
        if self._settings.get("enable_option_pwin", True) and not self._is_superseded(job.seq):
            with engine.lock:
                if engine.model is not model:
                    return
                option_pwins = _compute_option_pwins(
                    job.frame, job.sample, model, job.actions_decoded, job.bf16_enabled
                )

        if self._is_superseded(job.seq):
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._mark_done(job.seq, entity_loo, module_ablation, elapsed_ms, parity_diff, option_pwins=option_pwins)

        # Phase 2 (cache miss only): exact Add-One-In wishlist over character cards + obtainable relics
        if job.need_wishlist and self._settings.get("enable_wishlist", True) and not self._is_superseded(job.seq):
            wl = self._compute_wishlist(job, loc)
            if wl is not None and self._settings.get("enable_wishlist", True):
                self._mark_wishlist_done(job.seq, wl, job.wishlist_cache_key, job.wishlist_deck_alias_key, job.has_deck_zone)

    def _compute_wishlist(self, job: _PendingJob, loc: LocLookup) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        engine = job.engine
        model = job.model
        net = model.net
        tok = model.tok
        vocab = model.vocab
        char_key = str(job.meta.get("character") or "").upper()
        pools = self._get_pools(getattr(engine, "vocab_dir", None))
        card_pool = pools.cards_by_char.get(char_key, [])
        relic_pool_all = pools.relics_by_char.get(char_key, [])
        if not card_pool and not relic_pool_all:
            return {"status": "unavailable", "top_cards": [], "top_relics": [], "basis_zh": "", "elapsed_ms": 0.0}

        owned_relic_set = set(job.owned_relics)
        relic_pool = [
            r for r in relic_pool_all
            if (int(r["id"]) not in owned_relic_set) or bool(r.get("is_stackable"))
        ]
        acting_seat = int(job.frame.gvals[int(G.ACTING_SEAT)])
        if acting_seat < 0:
            acting_seat = 0
        target_zone = int(Zone.DECK) if job.has_deck_zone else int(Zone.DRAW)
        helpers = _build_add_one_helpers(job.sample, tok.layout, vocab, acting_seat, target_zone)
        owned_by_id = job.owned_cards_by_id or {}

        # Compute exact baseline pwin / pwin_logit under identical collate path for zero calibration drift
        with engine.lock:
            if engine.model is not model:
                return None
            model.raw_score_box[0] = None
            try:
                with torch.inference_mode(), torch.autocast(
                    model.device.type, dtype=torch.bfloat16, enabled=job.bf16_enabled
                ):
                    b0 = batch_to(tok.collate([job.sample]), model.device)
                    out0 = net(b0)
                    base_logit = float(out0["pwin_logit"][0].float().cpu())
                    base_pwin = float(torch.sigmoid(out0["pwin_logit"][0]).float().cpu())
            finally:
                model.raw_score_box[0] = None

        card_scores: list[tuple[float, float, float, dict[str, Any]]] = []
        for i in range(0, len(card_pool), _WISHLIST_CHUNK_SIZE):
            if self._is_superseded(job.seq) or (not self._settings.get("enable_wishlist", True)):
                return None
            chunk_meta = card_pool[i : i + _WISHLIST_CHUNK_SIZE]
            chunk_samples = [_make_add_card_sample(job.sample, entry, helpers) for entry in chunk_meta]
            with engine.lock:
                if engine.model is not model:
                    return None
                model.raw_score_box[0] = None
                try:
                    with torch.inference_mode(), torch.autocast(
                        model.device.type, dtype=torch.bfloat16, enabled=job.bf16_enabled
                    ):
                        bt = batch_to(tok.collate(chunk_samples), model.device)
                        out_c = net(bt)
                        plogits = out_c["pwin_logit"].float().cpu().tolist()
                        pwins = torch.sigmoid(out_c["pwin_logit"]).float().cpu().tolist()
                finally:
                    model.raw_score_box[0] = None
            for entry, pl, pw in zip(chunk_meta, plogits, pwins):
                card_scores.append((pl - base_logit, pw - base_pwin, pw, entry))

        relic_scores: list[tuple[float, float, float, dict[str, Any]]] = []
        n_owned_relics = len(job.owned_relics)
        for i in range(0, len(relic_pool), _WISHLIST_CHUNK_SIZE):
            if self._is_superseded(job.seq) or (not self._settings.get("enable_wishlist", True)):
                return None
            chunk_meta = relic_pool[i : i + _WISHLIST_CHUNK_SIZE]
            chunk_samples = [_make_add_relic_sample(job.sample, entry, n_owned_relics, helpers) for entry in chunk_meta]
            with engine.lock:
                if engine.model is not model:
                    return None
                model.raw_score_box[0] = None
                try:
                    with torch.inference_mode(), torch.autocast(
                        model.device.type, dtype=torch.bfloat16, enabled=job.bf16_enabled
                    ):
                        bt = batch_to(tok.collate(chunk_samples), model.device)
                        out_r = net(bt)
                        plogits = out_r["pwin_logit"].float().cpu().tolist()
                        pwins = torch.sigmoid(out_r["pwin_logit"]).float().cpu().tolist()
                finally:
                    model.raw_score_box[0] = None
            for entry, pl, pw in zip(chunk_meta, plogits, pwins):
                relic_scores.append((pl - base_logit, pw - base_pwin, pw, entry))

        card_scores.sort(key=lambda x: (-x[0], -x[1]))
        relic_scores.sort(key=lambda x: (-x[0], -x[1]))

        top_cards: list[dict[str, Any]] = []
        for d_logit, d_pw, new_pw, entry in card_scores:
            if d_logit <= 0.02 and d_pw <= 0.001:
                break
            cid = int(entry["id"])
            top_cards.append({
                "id": cid,
                "name": _format_card_name(vocab, loc, cid),
                "rarity_zh": entry["rarity_zh"],
                "delta_pwin": round(_safe_float(d_pw), 4),
                "new_pwin": round(_safe_float(new_pw), 4),
                "delta_logit": round(_safe_float(d_logit), 3),
                "owned": int(owned_by_id.get(cid, 0)),
            })
            if len(top_cards) >= 6:
                break

        top_relics: list[dict[str, Any]] = []
        for d_logit, d_pw, new_pw, entry in relic_scores:
            if d_logit <= 0.02 and d_pw <= 0.001:
                break
            rid = int(entry["id"])
            top_relics.append({
                "id": rid,
                "name": _format_relic_name(vocab, loc, rid),
                "rarity_zh": entry["rarity_zh"],
                "delta_pwin": round(_safe_float(d_pw), 4),
                "new_pwin": round(_safe_float(new_pw), 4),
                "delta_logit": round(_safe_float(d_logit), 3),
            })
            if len(top_relics) >= 6:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "ready",
            "basis_zh": "基于当前完整牌组" if job.has_deck_zone else "基于当前战斗牌堆",
            "elapsed_ms": round(elapsed_ms, 1),
            "top_cards": top_cards,
            "top_relics": top_relics,
        }

    def _mark_wishlist_done(
        self,
        seq: int,
        wishlist: dict[str, Any],
        cache_key: tuple[Any, ...] | None,
        deck_alias_key: tuple[Any, ...] | None,
        has_deck_zone: bool,
    ) -> None:
        with self._lock:
            if cache_key is not None:
                self._wishlist_cache[cache_key] = wishlist
                self._wishlist_cache.move_to_end(cache_key)
                while len(self._wishlist_cache) > 32:
                    self._wishlist_cache.popitem(last=False)
            if has_deck_zone and deck_alias_key is not None:
                self._last_deck_wishlist[deck_alias_key] = wishlist
                if len(self._last_deck_wishlist) > 16:
                    first_k = next(iter(self._last_deck_wishlist))
                    self._last_deck_wishlist.pop(first_k, None)
            for item in self._history:
                if item["seq"] == seq:
                    item["wishlist"] = dict(wishlist)
                    break

    def _mark_done(
        self,
        seq: int,
        entity_loo: list[dict[str, Any]],
        module_ablation: list[dict[str, Any]],
        elapsed_ms: float,
        parity_diff: float,
        error: str | None = None,
        option_pwins: dict[int, float] | None = None,
    ) -> None:
        with self._lock:
            for item in self._history:
                if item["seq"] == seq:
                    item["entity_loo"] = entity_loo
                    item["module_ablation"] = module_ablation
                    if option_pwins is not None:
                        item["option_pwins"] = dict(option_pwins)
                    item["xai_ms"] = round(elapsed_ms, 1)
                    item["parity_diff"] = round(parity_diff, 6)
                    item["status"] = "error" if error else "ready"
                    if error:
                        item["error"] = error
                    break

    def get_state(self, seq: int | None = None) -> dict[str, Any]:
        with self._lock:
            hist_brief = [
                {
                    "seq": h["seq"],
                    "time": h["meta"]["timestamp"],
                    "floor": h["meta"]["floor"],
                    "kind_zh": h["meta"]["kind_zh"],
                    "top1": h["actions"][0]["label"] if h["actions"] else "—",
                    "pwin": h["meta"]["pwin"],
                    "status": h["status"],
                }
                for h in self._history
            ]
            target = None
            if seq is not None:
                for h in self._history:
                    if h["seq"] == seq:
                        target = h
                        break
            if target is None:
                target = self._latest
            return {"current": target, "history": hist_brief}

    def start_http(self, host: str = DEFAULT_XAI_HOST, port: int | None = None) -> int:
        if self._http_server is not None:
            return self.port
        bind_port = self.port if port is None else port
        ctrl = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # keep advisor_server logs clean

            def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                qs = self.path.split("?", 1)[1] if "?" in self.path else ""
                if path == "/api/health":
                    body = json.dumps({"ok": True, "mod": "SpireAdvisorExplained", "paused": ctrl.is_paused()}).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path == "/api/control":
                    for part in qs.split("&"):
                        if part.startswith("paused="):
                            v = part[7:].strip().lower()
                            ctrl.set_paused(v in ("1", "true", "yes", "on"))
                    body = json.dumps({"ok": True, "paused": ctrl.is_paused()}).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path == "/api/settings":
                    patch: dict[str, bool] = {}
                    for part in qs.split("&"):
                        if "=" in part:
                            k, v = part.split("=", 1)
                            if k in _DEFAULT_SETTINGS:
                                patch[k] = v.strip().lower() in ("1", "true", "yes", "on")
                    cfg_out = ctrl.update_settings(patch) if patch else ctrl.get_settings()
                    body = json.dumps({"ok": True, "settings": cfg_out}, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                if path == "/api/hud":
                    alt_row: int | None = None
                    for part in qs.split("&"):
                        if part.startswith("alt_row="):
                            try:
                                alt_row = int(part[8:])
                            except ValueError:
                                pass
                    st = ctrl.get_state(seq=None)
                    hud_data = build_coach_view(st.get("current"), alt_row=alt_row)
                    hud_data["settings"] = ctrl.get_settings()
                    body = json.dumps(hud_data, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                    return
                self._send_bytes(b"Not Found", "text/plain; charset=utf-8", status=404)

        srv = _ThreadedHTTPServer((host, bind_port), _Handler)
        self._http_server = srv
        actual_port = int(srv.server_address[1])
        self.port = actual_port
        t = threading.Thread(target=srv.serve_forever, name="spire-xai-http", daemon=True)
        t.start()
        log.info("Spire Advisor Explained API listening on http://%s:%d", host, actual_port)
        return actual_port


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


_GLOBAL_CONTROLLER: SpireXAIController | None = None
_GLOBAL_INIT_LOCK = threading.Lock()


def get_controller() -> SpireXAIController:
    global _GLOBAL_CONTROLLER
    with _GLOBAL_INIT_LOCK:
        if _GLOBAL_CONTROLLER is None:
            _GLOBAL_CONTROLLER = SpireXAIController()
        return _GLOBAL_CONTROLLER


def start_xai_server(host: str = DEFAULT_XAI_HOST, port: int = DEFAULT_XAI_PORT) -> int | None:
    try:
        ctrl = get_controller()
        return ctrl.start_http(host=host, port=port)
    except Exception as e:
        log.warning("Spire Advisor Explained API failed to start on %s:%d (%s)", host, port, e)
        return None


