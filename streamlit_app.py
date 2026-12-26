"""Interactive test & inspection UI for the Shaastra 2027 Recommendation System.

Supports `fast`, `max`, and side-by-side `Compare fast vs. max` modes across all
three endpoints (`recommend_home`, `recommend_itinerary`, `recommend_similar`)
plus a Stage-3 constraint & model-internals inspector.

Zero-PII invariant: this app NEVER reads `User.csv`, `interactions.parquet`,
emails, or user hashes.
"""

from __future__ import annotations

import faiss

if hasattr(faiss, "omp_set_num_threads"):
    faiss.omp_set_num_threads(1)

import html
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import streamlit as st

from src.config import FESTIVAL_DATES, IST, settings
from src.etl.normalize_profile import normalize_user_profile
from src.models.build_index import load_catalog
from src.models.reranker_ce import build_user_card
from src.ranking.constraints import (
    build_confirmed_intervals,
    build_unknown_batch_intervals,
    evaluate_item,
)
from src.ranking.pipeline import RecommendationService
from src.schemas.api import (
    HomeRecommendRequest,
    HomeRecommendResponse,
    ItineraryRecommendRequest,
    RecommendedItem,
)
from src.schemas.catalog import CatalogItem, Session
from src.schemas.common import (
    PassportType,
    RegistrationStatus,
    Role,
    SelectedSlot,
    SessionMode,
    Vertical,
)
from src.service_factory import build_recommendation_service
from src.services.cache import MemoryCache

CATALOG_PATH = Path("data/processed/unified_catalog.json")
GRADED_PERSONAS_PATH = Path("data/eval/graded_personas.json")
LTR_WEIGHTS_PATH = Path("data/artifacts/max/ltr_weights.json")
ABLATION_LOG_PATH = Path("data/artifacts/ablation_log.csv")
EVAL_SNAPSHOT_NOW = datetime.fromisoformat("2026-12-19T22:50:00+05:30")

_ROLE_TO_CLASS: dict[str, str | None] = {
    "school_student": "SCHOOL",
    "industry": "PROFESSIONAL",
    "college_student": "COLLEGE",
    "general_public": None,
}

_BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "Custom": {
        "description": "Configure your own profile, basket, and schedule constraints.",
        "request": {
            "user_id": "custom_ui_user",
            "role": "college_student",
            "course": "B.Tech",
            "specialization": "",
            "profession": "",
            "interests": [],
            "registered_item_ids": [],
            "cart_item_ids": [],
            "pending_workshop_ids": [],
            "passport_tier_rank": 0,
            "pending_passport_type": None,
            "attending_days": [],
            "ioh_selected_slot": None,
            "is_person_with_disability": False,
            "allow_unknown_batch_soft_warning": False,
        },
    },
    "P3_ZeroClick_Biotech": {
        "description": "Zero-click B.Tech Biotechnology student with no onboarding chips or registrations.",
        "request": {
            "user_id": "p3_zeroclick_biotech",
            "role": "college_student",
            "course": "B.Tech",
            "specialization": "Biotechnology",
            "profession": "",
            "interests": [],
            "registered_item_ids": [],
            "cart_item_ids": [],
            "pending_workshop_ids": [],
            "passport_tier_rank": 0,
            "pending_passport_type": None,
            "attending_days": [],
            "ioh_selected_slot": None,
            "is_person_with_disability": False,
            "allow_unknown_batch_soft_warning": False,
        },
    },
    "P7_Anon_ColdStart": {
        "description": "Anonymous cold-start visitor with no role details, chips, or registrations.",
        "request": {
            "user_id": "p7_anon_coldstart",
            "role": "general_public",
            "course": "",
            "specialization": "",
            "profession": "",
            "interests": [],
            "registered_item_ids": [],
            "cart_item_ids": [],
            "pending_workshop_ids": [],
            "passport_tier_rank": 0,
            "pending_passport_type": None,
            "attending_days": [],
            "ioh_selected_slot": None,
            "is_person_with_disability": False,
            "allow_unknown_batch_soft_warning": False,
        },
    },
}


# ---------------------------------------------------------------------------
# Cached loaders (zero PII)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_ui_catalog() -> list[CatalogItem]:
    items = load_catalog(CATALOG_PATH)
    return [i for i in items if i.vertical != Vertical.PASSPORT]


@st.cache_data(show_spinner=False)
def load_presets() -> dict[str, dict[str, Any]]:
    presets = dict(_BUILTIN_PRESETS)
    if GRADED_PERSONAS_PATH.exists():
        raw = json.loads(GRADED_PERSONAS_PATH.read_text(encoding="utf-8"))
        for entry in raw:
            pid = str(entry.get("persona_id", "")).strip()
            if pid:
                presets[pid] = {
                    "description": str(entry.get("description", "")),
                    "request": dict(entry.get("request", {})),
                }
    return presets


@st.cache_resource(show_spinner=False)
def get_service(profile: Literal["fast", "max"]) -> RecommendationService:
    return build_recommendation_service(profile=profile, cache=MemoryCache())


def ensure_service(profile: Literal["fast", "max"]) -> RecommendationService:
    label = (
        "Loading max profile (bge-large + BM25 + RP3beta + Cross-Encoder + LTR)..."
        if profile == "max"
        else "Loading fast profile (bge-small + FAISS + CF)..."
    )
    with st.spinner(label):
        return get_service(profile)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_item_option(item: CatalogItem) -> str:
    if item.registration_status == RegistrationStatus.CLOSED:
        return f"{item.title} [CLOSED]"
    return f"{item.title} ({item.vertical.value})"


def format_session_line(session: Session) -> str:
    start_dt = datetime.fromisoformat(session.start_iso).astimezone(IST)
    end_dt = datetime.fromisoformat(session.end_iso).astimezone(IST)
    date_str = start_dt.strftime("%b %d, %Y")
    time_range = f"{start_dt.strftime('%I:%M %p').lstrip('0')} – {end_dt.strftime('%I:%M %p').lstrip('0')} IST"
    prefix = f"{session.label}: " if session.label and session.label.lower() not in {"session", "default"} else ""
    return f"{prefix}{date_str}, {time_range}"


def render_tags_html(tags: list[str]) -> str:
    if not tags:
        return ""
    chips = []
    for tag in tags:
        safe = html.escape(tag)
        chips.append(
            f"<span style='display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;"
            f"border-radius:999px;font-size:0.75rem;font-weight:500;"
            f"background:rgba(128,128,128,0.16);border:1px solid rgba(128,128,128,0.28);'>"
            f"{safe}</span>"
        )
    return "".join(chips)


def render_rank_delta_html(delta_label: str) -> str:
    if delta_label == "NEW":
        color, bg = "#065f46", "rgba(16,185,129,0.18)"
    elif delta_label.startswith("↑"):
        color, bg = "#1d4ed8", "rgba(59,130,246,0.18)"
    elif delta_label.startswith("↓"):
        color, bg = "#b45309", "rgba(245,158,11,0.20)"
    else:
        color, bg = "#52525b", "rgba(128,128,128,0.15)"
    safe = html.escape(delta_label)
    return (
        f"<span style='display:inline-block;padding:1px 7px;margin-left:6px;"
        f"border-radius:6px;font-size:0.74rem;font-weight:600;color:{color};background:{bg};'>"
        f"{safe}</span>"
    )


def compute_rank_delta(item_id: str, max_rank: int, fast_rank_map: dict[str, int]) -> str:
    if item_id not in fast_rank_map:
        return "NEW"
    diff = fast_rank_map[item_id] - max_rank
    if diff > 0:
        return f"↑{diff}"
    if diff < 0:
        return f"↓{abs(diff)}"
    return "="


def render_item_card(
    item: RecommendedItem,
    rank: int,
    *,
    catalog_by_id: dict[str, CatalogItem],
    delta_label: str | None = None,
    show_vertical: bool = False,
) -> None:
    cat_item = catalog_by_id.get(item.item_id)
    is_online = bool(cat_item and cat_item.is_online)
    delta_html = render_rank_delta_html(delta_label) if delta_label else ""
    vertical_badge = (
        f"<span style='display:inline-block;padding:1px 7px;margin-right:6px;"
        f"border-radius:6px;font-size:0.72rem;font-weight:600;"
        f"background:rgba(99,102,241,0.18);border:1px solid rgba(99,102,241,0.32);'>"
        f"{html.escape(item.vertical.value.upper())}</span>"
        if show_vertical
        else ""
    )

    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.markdown(
                f"{vertical_badge}<strong>#{rank} {html.escape(item.title)}</strong>{delta_html}",
                unsafe_allow_html=True,
            )
        with top_right:
            st.markdown(
                f"<div style='text-align:right;font-variant-numeric:tabular-nums;"
                f"font-size:0.88rem;opacity:0.85;'><strong>{item.score:.4f}</strong></div>",
                unsafe_allow_html=True,
            )
        st.caption(item.reason)
        if item.tags:
            st.markdown(render_tags_html(item.tags), unsafe_allow_html=True)
        if is_online and not item.available_sessions:
            st.caption("Format: Online")
        elif is_online:
            st.caption("Format: Online · " + " | ".join(format_session_line(s) for s in item.available_sessions))
        elif item.available_sessions:
            for sess in item.available_sessions[:3]:
                st.caption(f"Schedule: {format_session_line(sess)}")
            if len(item.available_sessions) > 3:
                st.caption(f"+ {len(item.available_sessions) - 3} more sessions")


def apply_preset_to_state(preset_name: str, preset_data: dict[str, Any], valid_ids: set[str]) -> None:
    req = preset_data.get("request", {})
    role_val = str(req.get("role", "college_student"))
    if role_val not in {r.value for r in Role}:
        role_val = "college_student"
    st.session_state["ui_role"] = role_val
    st.session_state["ui_course"] = str(req.get("course") or "")
    st.session_state["ui_specialization"] = str(req.get("specialization") or "")
    st.session_state["ui_profession"] = str(req.get("profession") or "")
    st.session_state["ui_interests"] = ", ".join(req.get("interests") or [])
    st.session_state["ui_reg_ids"] = [i for i in (req.get("registered_item_ids") or []) if i in valid_ids]
    st.session_state["ui_cart_ids"] = [i for i in (req.get("cart_item_ids") or []) if i in valid_ids]
    st.session_state["ui_pending_ids"] = [i for i in (req.get("pending_workshop_ids") or []) if i in valid_ids]
    st.session_state["ui_passport_rank"] = int(req.get("passport_tier_rank") or 0)
    ppt = req.get("pending_passport_type")
    st.session_state["ui_pending_passport"] = ppt if ppt in {p.value for p in PassportType} else "None"
    st.session_state["ui_attending_days"] = [
        d for d in (req.get("attending_days") or []) if d in FESTIVAL_DATES
    ]
    slot = req.get("ioh_selected_slot")
    st.session_state["ui_ioh_slot"] = slot if slot in {s.value for s in SelectedSlot} else "None"
    st.session_state["ui_pwd"] = bool(req.get("is_person_with_disability", False))
    st.session_state["ui_soft_warn"] = bool(req.get("allow_unknown_batch_soft_warning", False))
    st.session_state["ui_selected_session_labels"] = dict(
        req.get("selected_session_labels") or {}
    )
    st.session_state["ui_user_id"] = str(req.get("user_id") or f"ui_{preset_name.lower()}")
    st.session_state["last_preset"] = preset_name


def build_home_request_from_state() -> HomeRecommendRequest:
    interests = [s.strip() for s in str(st.session_state.get("ui_interests", "")).split(",") if s.strip()]
    ppt_raw = st.session_state.get("ui_pending_passport", "None")
    slot_raw = st.session_state.get("ui_ioh_slot", "None")
    return HomeRecommendRequest(
        user_id=str(st.session_state.get("ui_user_id") or "custom_ui_user"),
        role=Role(st.session_state.get("ui_role", "college_student")),
        course=st.session_state.get("ui_course", "").strip() or None,
        specialization=st.session_state.get("ui_specialization", "").strip() or None,
        profession=st.session_state.get("ui_profession", "").strip() or None,
        interests=interests,
        registered_item_ids=list(st.session_state.get("ui_reg_ids", [])),
        cart_item_ids=list(st.session_state.get("ui_cart_ids", [])),
        pending_workshop_ids=list(st.session_state.get("ui_pending_ids", [])),
        passport_tier_rank=int(st.session_state.get("ui_passport_rank", 0)),
        pending_passport_type=PassportType(ppt_raw) if ppt_raw != "None" else None,
        attending_days=list(st.session_state.get("ui_attending_days", [])),
        ioh_selected_slot=SelectedSlot(slot_raw) if slot_raw != "None" else None,
        is_person_with_disability=bool(st.session_state.get("ui_pwd", False)),
        selected_session_labels=dict(st.session_state.get("ui_selected_session_labels", {})),
        allow_unknown_batch_soft_warning=bool(st.session_state.get("ui_soft_warn", False)),
        top_k_per_rail=int(st.session_state.get("ui_top_k", 5)),
    )


def get_confirmed_and_soft_intervals(
    req: HomeRecommendRequest,
    catalog_by_id: dict[str, CatalogItem],
) -> tuple[list[tuple[datetime, datetime]], list[tuple[datetime, datetime]]]:
    hard_reg_ids = req.registered_item_ids
    soft_intervals: list[tuple[datetime, datetime]] = []
    if req.allow_unknown_batch_soft_warning:
        hard_reg_ids = [
            iid
            for iid in req.registered_item_ids
            if not (
                (it := catalog_by_id.get(iid)) is not None
                and it.session_mode == SessionMode.CHOOSE_ONE
                and not req.selected_session_labels.get(iid, "").strip()
            )
        ]
        soft_intervals = build_unknown_batch_intervals(
            req.registered_item_ids, catalog_by_id, req.selected_session_labels
        )
    confirmed_intervals = build_confirmed_intervals(
        hard_reg_ids, catalog_by_id, req.selected_session_labels
    )
    return confirmed_intervals, soft_intervals


def run_home_call(
    service: RecommendationService,
    req: HomeRecommendRequest,
    now_dt: datetime,
) -> tuple[HomeRecommendResponse, float]:
    t0 = time.perf_counter()
    resp = service.recommend_home(req, now=now_dt)
    ms = (time.perf_counter() - t0) * 1000.0
    return resp, ms


def render_upsell_banner(upsells: list[RecommendedItem]) -> None:
    if not upsells:
        return
    with st.container(border=True):
        st.markdown("**Recommended Passes & Combos**")
        cols = st.columns(len(upsells))
        for col, up in zip(cols, upsells):
            with col:
                st.markdown(f"**{up.title}**")
                st.caption(up.reason)
                if up.tags:
                    st.markdown(render_tags_html(up.tags), unsafe_allow_html=True)


def render_single_home_view(
    profile: str,
    resp: HomeRecommendResponse,
    latency_ms: float,
    catalog_by_id: dict[str, CatalogItem],
) -> None:
    m1, m2, m3, m4, m5 = st.columns([0.8, 1.5, 0.9, 1.2, 1.2])
    m1.metric("Profile", profile)
    m2.metric("Strategy", resp.strategy)
    m3.metric("Latency", f"{latency_ms:.1f} ms")
    m4.metric("Workshops / Events", f"{len(resp.rails.workshops)} / {len(resp.rails.events)}")
    m5.metric("IOH Labs / Upsells", f"{len(resp.rails.ioh_labs)} / {len(resp.rails.upsells)}")

    render_upsell_banner(resp.rails.upsells)

    sections = [
        ("Workshops", resp.rails.workshops),
        ("Events", resp.rails.events),
        ("IOH Labs", resp.rails.ioh_labs),
    ]
    for heading, items in sections:
        st.subheader(heading)
        if not items:
            st.info(f"No eligible {heading.lower()} matched the active filters.")
            continue
        for idx, rec in enumerate(items, start=1):
            render_item_card(rec, idx, catalog_by_id=catalog_by_id)


def render_compare_home_view(
    fast_resp: HomeRecommendResponse,
    fast_ms: float,
    max_resp: HomeRecommendResponse,
    max_ms: float,
    catalog_by_id: dict[str, CatalogItem],
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("fast strategy", fast_resp.strategy)
    c2.metric("fast latency", f"{fast_ms:.1f} ms")
    c3.metric("max strategy", max_resp.strategy)
    c4.metric("max latency", f"{max_ms:.1f} ms")

    if max_resp.rails.upsells or fast_resp.rails.upsells:
        render_upsell_banner(max_resp.rails.upsells or fast_resp.rails.upsells)

    rail_specs = [
        ("Workshops", fast_resp.rails.workshops, max_resp.rails.workshops),
        ("Events", fast_resp.rails.events, max_resp.rails.events),
        ("IOH Labs", fast_resp.rails.ioh_labs, max_resp.rails.ioh_labs),
    ]
    for heading, fast_items, max_items in rail_specs:
        st.subheader(heading)
        fast_rank_map = {item.item_id: rank for rank, item in enumerate(fast_items, start=1)}
        col_fast, col_max = st.columns(2)
        with col_fast:
            st.caption(f"FAST · {len(fast_items)} items · {fast_ms:.1f} ms")
            if not fast_items:
                st.info("No eligible items.")
            for idx, rec in enumerate(fast_items, start=1):
                render_item_card(rec, idx, catalog_by_id=catalog_by_id)
        with col_max:
            st.caption(f"MAX · {len(max_items)} items · {max_ms:.1f} ms · delta vs fast")
            if not max_items:
                st.info("No eligible items.")
            for idx, rec in enumerate(max_items, start=1):
                delta = compute_rank_delta(rec.item_id, idx, fast_rank_map)
                render_item_card(rec, idx, catalog_by_id=catalog_by_id, delta_label=delta)


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Shaastra 2027 Recommender Inspector",
        layout="wide",
    )

    non_passport_catalog = load_ui_catalog()
    catalog_by_id = {item.item_id: item for item in non_passport_catalog}
    sorted_catalog = sorted(
        non_passport_catalog,
        key=lambda i: (i.vertical.value, i.title.lower()),
    )
    item_ids_all = [item.item_id for item in sorted_catalog]
    valid_id_set = set(item_ids_all)
    label_by_id = {item.item_id: format_item_option(item) for item in sorted_catalog}

    presets = load_presets()
    preset_names = list(presets.keys())

    if "last_preset" not in st.session_state:
        default_preset = "P3_ZeroClick_Biotech" if "P3_ZeroClick_Biotech" in presets else "Custom"
        apply_preset_to_state(default_preset, presets[default_preset], valid_id_set)
        st.session_state["ui_preset"] = default_preset
        st.session_state["ui_top_k"] = 5
        st.session_state["ui_use_eval_clock"] = True

    st.title("Shaastra 2027 Recommendation System — Inspector")
    st.caption(
        "Interactive test bench for `fast` (bge-small + FAISS + CF) and `max` "
        "(bge-large + BM25 + RP3β + Cross-Encoder + LTR) profiles. Zero PII loaded."
    )

    # ------------------------- Sidebar -------------------------
    with st.sidebar:
        st.header("Profile & Constraints")
        has_fast_artifacts = (settings.artifacts_dir / "faiss_index.bin").exists()
        has_max_artifacts = (settings.artifacts_dir / "max" / "faiss_index.bin").exists()
        mode_options: list[str] = []
        if has_max_artifacts:
            mode_options.append("max")
        if has_fast_artifacts:
            mode_options.append("fast")
        if has_fast_artifacts and has_max_artifacts:
            mode_options.append("Compare fast vs. max")
        if not mode_options:
            mode_options = ["max"]
        mode = st.radio(
            "Inference Mode",
            options=mode_options,
            index=0,
            key="ui_mode",
        )
        if mode == "Compare fast vs. max":
            st.caption("Loads both profiles (~1.8–3.0 GB VRAM in FP16 on CUDA).")

        selected_preset = st.selectbox(
            "Preset Persona",
            options=preset_names,
            key="ui_preset",
        )
        if selected_preset != st.session_state.get("last_preset"):
            apply_preset_to_state(selected_preset, presets[selected_preset], valid_id_set)
            st.rerun()

        preset_desc = presets.get(selected_preset, {}).get("description", "")
        if preset_desc:
            st.caption(preset_desc)

        with st.form("recommender_controls_form"):
            st.subheader("User Profile")
            st.selectbox(
                "Role",
                options=["college_student", "school_student", "industry", "general_public"],
                key="ui_role",
            )
            st.text_input("Course", key="ui_course", placeholder="e.g., B.Tech, B.S., M.Tech, MBA")
            st.text_input(
                "Specialization",
                key="ui_specialization",
                placeholder="e.g., Biotechnology, CSE, Mechanical, Chemistry",
            )
            st.text_input(
                "Profession (for industry)",
                key="ui_profession",
                placeholder="e.g., Embedded Engineer, Product Manager",
            )
            st.text_input(
                "Interests (comma-separated)",
                key="ui_interests",
                placeholder="e.g., Generative AI, Robotics, Quantum",
            )

            st.subheader("Registrations & Basket")
            st.multiselect(
                "Registered items",
                options=item_ids_all,
                format_func=lambda iid: label_by_id[iid],
                key="ui_reg_ids",
            )
            st.multiselect(
                "Cart items",
                options=item_ids_all,
                format_func=lambda iid: label_by_id[iid],
                key="ui_cart_ids",
            )
            st.multiselect(
                "Pending workshop orders",
                options=item_ids_all,
                format_func=lambda iid: label_by_id[iid],
                key="ui_pending_ids",
            )
            st.slider("Passport tier rank (0 = none, 4 = Platinum)", 0, 4, key="ui_passport_rank")
            st.selectbox(
                "Pending passport checkout",
                options=["None"] + [p.value for p in PassportType],
                key="ui_pending_passport",
            )

            st.subheader("Schedule & Guardrails")
            st.multiselect(
                "Attending days (empty = all days)",
                options=list(FESTIVAL_DATES),
                key="ui_attending_days",
            )
            st.selectbox(
                "IOH selected slot",
                options=["None"] + [s.value for s in SelectedSlot],
                key="ui_ioh_slot",
            )
            st.checkbox("Prefer accessible / ground-floor venues", key="ui_pwd")
            st.checkbox(
                "Allow unknown-batch soft warning (relaxes strict 0% conflict block)",
                key="ui_soft_warn",
            )
            st.checkbox(
                "Use eval snapshot time (2026-12-19 22:50 IST)",
                key="ui_use_eval_clock",
            )
            st.slider("Top-K per rail", min_value=3, max_value=10, key="ui_top_k")

            st.form_submit_button("Run Recommendations", type="primary", use_container_width=True)

    # ------------------------- Execute selected profile(s) -------------------------
    req = build_home_request_from_state()
    now_dt = EVAL_SNAPSHOT_NOW if st.session_state.get("ui_use_eval_clock", True) else datetime.now(IST)
    st.caption(f"Evaluation clock: `{now_dt.astimezone(IST).strftime('%Y-%m-%d %H:%M IST')}`")

    if mode == "Compare fast vs. max":
        fast_svc = ensure_service("fast")
        max_svc = ensure_service("max")
        primary_svc = max_svc
        primary_profile: Literal["fast", "max"] = "max"
    elif mode == "max":
        max_svc = ensure_service("max")
        fast_svc = None
        primary_svc = max_svc
        primary_profile = "max"
    else:
        fast_svc = ensure_service("fast")
        max_svc = None
        primary_svc = fast_svc
        primary_profile = "fast"

    # ------------------------- Main Tabs -------------------------
    tab_home, tab_itin, tab_sim, tab_debug = st.tabs(
        ["Home Recommendations", "Day Itinerary", "Similar Items", "Under the Hood"]
    )

    with tab_home:
        if mode == "Compare fast vs. max" and fast_svc is not None and max_svc is not None:
            fast_resp, fast_ms = run_home_call(fast_svc, req, now_dt)
            max_resp, max_ms = run_home_call(max_svc, req, now_dt)
            render_compare_home_view(fast_resp, fast_ms, max_resp, max_ms, catalog_by_id)
        else:
            resp, elapsed_ms = run_home_call(primary_svc, req, now_dt)
            render_single_home_view(primary_profile, resp, elapsed_ms, catalog_by_id)

    with tab_itin:
        active_day = st.selectbox(
            "Active festival day",
            options=list(FESTIVAL_DATES),
            index=1,
            key="ui_active_day",
        )
        confirmed_intervals, _ = get_confirmed_and_soft_intervals(req, catalog_by_id)
        confirmed_set = {
            (s.astimezone(IST), e.astimezone(IST)) for s, e in confirmed_intervals
        }
        blocked_today: list[tuple[datetime, datetime, str]] = []
        for iid in req.registered_item_ids:
            it = catalog_by_id.get(iid)
            if it is None:
                continue
            chosen = req.selected_session_labels.get(iid, "").strip().lower()
            if it.session_mode == SessionMode.CHOOSE_ONE:
                if chosen:
                    matched = [s for s in it.sessions if s.label.strip().lower() == chosen]
                    target_sessions = matched if matched else it.sessions
                elif req.allow_unknown_batch_soft_warning:
                    continue
                else:
                    target_sessions = it.sessions
            else:
                target_sessions = it.sessions
            for sess in target_sessions:
                s_dt = datetime.fromisoformat(sess.start_iso).astimezone(IST)
                e_dt = datetime.fromisoformat(sess.end_iso).astimezone(IST)
                if s_dt.date().isoformat() == active_day and (s_dt, e_dt) in confirmed_set:
                    blocked_today.append((s_dt, e_dt, f"{it.title} ({sess.label})"))
        blocked_today.sort(key=lambda x: x[0])

        with st.expander(f"Confirmed / blocked intervals on {active_day} ({len(blocked_today)})", expanded=bool(blocked_today)):
            if not blocked_today:
                st.caption("No registered sessions block this day.")
            else:
                for s_dt, e_dt, label in blocked_today:
                    st.markdown(
                        f"- **{s_dt.strftime('%I:%M %p').lstrip('0')} – {e_dt.strftime('%I:%M %p').lstrip('0')} IST**: {label}"
                    )

        itin_req = ItineraryRecommendRequest(
            **req.model_dump(),
            active_day=active_day,
        )
        t0 = time.perf_counter()
        itin_items = primary_svc.recommend_itinerary(itin_req, now=now_dt)
        itin_ms = (time.perf_counter() - t0) * 1000.0
        st.caption(
            f"Profile: `{primary_profile}` · Day: `{active_day}` · "
            f"{len(itin_items)} conflict-free recommendations · `{itin_ms:.1f} ms`"
        )
        if not itin_items:
            st.info(f"No conflict-free recommendations available for {active_day}.")
        else:
            for idx, rec in enumerate(itin_items, start=1):
                render_item_card(rec, idx, catalog_by_id=catalog_by_id, show_vertical=True)

    with tab_sim:
        anchor_id = st.selectbox(
            "Anchor item (includes CLOSED workshops)",
            options=item_ids_all,
            format_func=lambda iid: label_by_id[iid],
            key="ui_similar_anchor",
        )
        t0 = time.perf_counter()
        similar_items = primary_svc.recommend_similar(
            anchor_id,
            role=req.role.value,
            registered_item_ids=req.registered_item_ids,
            passport_tier_rank=req.passport_tier_rank,
            now=now_dt,
        )
        sim_ms = (time.perf_counter() - t0) * 1000.0
        anchor_obj = catalog_by_id.get(anchor_id)
        if anchor_obj is not None:
            st.caption(
                f"Profile: `{primary_profile}` · Anchor: **{anchor_obj.title}** "
                f"({anchor_obj.vertical.value}) · `{sim_ms:.1f} ms`"
            )
        if not similar_items:
            st.info("No similar items found.")
        else:
            for idx, rec in enumerate(similar_items, start=1):
                render_item_card(rec, idx, catalog_by_id=catalog_by_id, show_vertical=True)

    with tab_debug:
        st.subheader("1. Profile Normalization & Active Signal Mode")
        norm = normalize_user_profile(
            specialization=req.specialization,
            course=req.course,
            profession=req.profession,
            user_class=_ROLE_TO_CLASS.get(req.role.value),
            interests=req.interests,
        )
        reg_set = set(req.registered_item_ids)
        clean_cart = [iid for iid in req.cart_item_ids if iid not in reg_set]
        clean_pending = [iid for iid in req.pending_workshop_ids if iid not in reg_set]
        synth = primary_svc._synthesize_interactions(req, (), clean_cart, clean_pending)
        _, active_signal_mode = primary_svc._compute_user_vec(req, synth)

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("primary_branch", norm.primary_branch)
        d2.metric("degree", norm.degree or "—")
        d3.metric("year_tier", norm.year_tier)
        d4.metric("signal_mode", active_signal_mode)
        d5.metric("secondary_branches", ", ".join(norm.secondary_branches) or "—")
        st.markdown("**Normalized `query_text`:**")
        st.code(norm.query_text or "(empty)", language=None)

        if primary_profile == "max":
            st.subheader("2. Cross-Encoder User Card (`max` profile, zero PII)")
            seed_items = [
                catalog_by_id[iid]
                for iid in dict.fromkeys(req.registered_item_ids + clean_cart + clean_pending)
                if iid in catalog_by_id
            ]
            user_card = build_user_card(
                role=req.role.value,
                specialization=req.specialization,
                course=req.course,
                profession=req.profession,
                interests=req.interests,
                seed_items=seed_items,
                enriched_by_id=primary_svc.enriched_by_id,
                is_person_with_disability=req.is_person_with_disability,
            )
            st.code(user_card or "(empty user card)", language=None)
        else:
            st.subheader("2. Cross-Encoder User Card")
            st.caption("Switch Inference Mode to `max` or `Compare fast vs. max` to inspect the cross-encoder user card.")

        st.subheader("3. Stage-3 Filtered-Out Items (`evaluate_item`)")
        confirmed_intervals, soft_intervals = get_confirmed_and_soft_intervals(req, catalog_by_id)
        attending_set = set(req.attending_days) if req.attending_days else None
        cart_pending_set = set(clean_cart + clean_pending)
        rejected_rows: list[dict[str, str]] = []
        reason_counts: Counter[str] = Counter()

        for item in sorted_catalog:
            res = evaluate_item(
                item,
                role=req.role,
                registered_item_ids=reg_set,
                cart_or_pending_ids=cart_pending_set,
                confirmed_intervals=confirmed_intervals,
                catalog_by_id=catalog_by_id,
                attending_days=attending_set,
                active_day=None,
                now=now_dt,
                soft_warning_intervals=soft_intervals or None,
            )
            if not res.allowed:
                reason = res.reject_reason or "rejected"
                reason_counts[reason] += 1
                rejected_rows.append(
                    {
                        "title": item.title,
                        "vertical": item.vertical.value,
                        "reject_reason": reason,
                    }
                )

        st.caption(
            f"Allowed: **{len(sorted_catalog) - len(rejected_rows)}** · "
            f"Filtered out: **{len(rejected_rows)}** · Total non-passport items: **{len(sorted_catalog)}**"
        )
        if reason_counts:
            summary_df = pd.DataFrame(
                [{"reject_reason": k, "count": v} for k, v in reason_counts.most_common()]
            )
            st.dataframe(summary_df, hide_index=True, use_container_width=True)

            search_col, reason_col = st.columns([2, 1])
            with search_col:
                search_q = st.text_input("Search filtered-out items", key="ui_filter_search").strip().lower()
            with reason_col:
                selected_reasons = st.multiselect(
                    "Filter by reject_reason",
                    options=sorted(reason_counts.keys()),
                    key="ui_filter_reasons",
                )
            filtered_rows = [
                r
                for r in rejected_rows
                if (not search_q or search_q in r["title"].lower() or search_q in r["reject_reason"].lower())
                and (not selected_reasons or r["reject_reason"] in selected_reasons)
            ]
            st.dataframe(pd.DataFrame(filtered_rows), hide_index=True, use_container_width=True)
        else:
            st.success("No catalog items are currently filtered out.")

        with st.expander("4. Model Weights & Ablations (read-only)", expanded=False):
            if LTR_WEIGHTS_PATH.exists():
                weights = json.loads(LTR_WEIGHTS_PATH.read_text(encoding="utf-8"))
                st.markdown("**`cross_vertical` & locked `mmr_lambda`**")
                cv = weights.get("cross_vertical", {})
                w_cols = st.columns(4)
                w_cols[0].metric("mmr_lambda", str(weights.get("mmr_lambda", "—")))
                w_cols[1].metric("w_ce_ws", str(cv.get("w_ce_ws", "—")))
                w_cols[2].metric("w_ce_ev", str(cv.get("w_ce_ev", "—")))
                w_cols[3].metric("w_ce_ioh", str(cv.get("w_ce_ioh", "—")))
                st.caption(f"Cross-encoder model: `{cv.get('ce_model', '—')}`")

                c_warm, c_zc = st.columns(2)
                for col, key, heading in (
                    (c_warm, "warm", "Warm Workshop LTR Feature Weights"),
                    (c_zc, "zeroclick", "Zero-Click Workshop LTR Feature Weights"),
                ):
                    with col:
                        st.markdown(f"**{heading}**")
                        block = weights.get(key) or {}
                        feats = block.get("features") or []
                        coefs = block.get("coef") or []
                        if feats and len(feats) == len(coefs):
                            chart_df = pd.DataFrame(
                                {"feature": feats, "weight": coefs}
                            ).set_index("feature")
                            st.bar_chart(chart_df)
                            st.caption(
                                f"model_type: `{block.get('model_type', '—')}` · "
                                f"C: `{block.get('reg_c', '—')}` · "
                                f"intercept: `{block.get('intercept', '—')}`"
                            )
                        else:
                            st.caption("No weights available.")
            else:
                st.warning(f"Missing `{LTR_WEIGHTS_PATH}`.")

            st.markdown("**Ablation Log (`data/artifacts/ablation_log.csv`)**")
            if ABLATION_LOG_PATH.exists():
                abl_df = pd.read_csv(ABLATION_LOG_PATH)
                st.dataframe(abl_df, hide_index=True, use_container_width=True)
            else:
                st.caption("`ablation_log.csv` not found.")


if __name__ == "__main__":
    main()
