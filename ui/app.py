"""Streamlit Live Demo Dashboard for the Smart LLM Router.

Launch:
    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when invoked via `streamlit run ui/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_DIR, load_settings
from src.evaluation.benchmark import run_workload_benchmark
from src.gateway.metrics import TelemetryTracker
from src.gateway.router_service import SmartRouterService
from src.providers.factory import build_provider
from src.router_model.predictor import RouterPredictor

st.set_page_config(
    page_title="Smart LLM Router — PyTorch Complexity Gateway",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling for KPI cards and badges
st.markdown(
    """
    <style>
    .tier-badge-fast {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: #0f5132;
        color: #d1e7dd;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .tier-badge-strong {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: #4c1d95;
        color: #ede9fe;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .hero-banner {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(16,185,129,0.14), rgba(99,102,241,0.16));
        border: 1px solid rgba(148,163,184,0.28);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading PyTorch DistilBERT Router...")
def get_cached_predictor(model_dir_str: str) -> RouterPredictor:
    return RouterPredictor(model_dir=Path(model_dir_str))


if "tracker" not in st.session_state:
    st.session_state["tracker"] = TelemetryTracker()
if "last_comparison" not in st.session_state:
    st.session_state["last_comparison"] = None
if "benchmark_result" not in st.session_state:
    st.session_state["benchmark_result"] = None
if "prompt_input" not in st.session_state:
    st.session_state["prompt_input"] = "What is the capital of France?"

settings = load_settings()
predictor = get_cached_predictor(str(settings.resolve_model_dir()))

# =============================================================================
# Sidebar — Routing Controls & Multi-Provider Config
# =============================================================================
with st.sidebar:
    st.title("⚡ Smart LLM Router")
    st.caption("PyTorch DistilBERT Complexity Gateway")

    if predictor.is_neural_loaded:
        temp_val = float(predictor.meta.get("temperature", 1.0))
        acc_txt = ""
        if predictor.eval_report:
            acc = predictor.eval_report["test_metrics"]["accuracy"] * 100
            f1 = predictor.eval_report["test_metrics"]["f1"] * 100
            acc_txt = f"\n- Held-out Test: **{acc:.1f}% Acc / {f1:.1f}% F1**"
        st.success(
            f"**PyTorch Encoder Active**\n"
            f"- Model: `{predictor.meta.get('encoder_name', 'distilbert-base-uncased')}`\n"
            f"- Calibrated Temp `T = {temp_val:.3f}`"
            f"{acc_txt}"
        )
    else:
        st.warning(
            "Trained PyTorch weights not found yet (heuristic fallback active). "
            "Run `python -m src.router_model.train` to fine-tune DistilBERT."
        )

    st.divider()
    st.subheader("Routing Policy")
    threshold = st.slider(
        "Complexity Threshold P(complex)",
        min_value=0.15,
        max_value=0.90,
        value=float(settings.router_complexity_threshold),
        step=0.05,
        help="Prompts with calibrated P(complex) >= threshold route to the Strong Frontier LLM; lower scores route to the Fast Open model.",
    )
    st.caption(
        f"Score **< {threshold:.2f}** → Fast Tier | Score **>= {threshold:.2f}** → Strong Frontier Tier"
    )

    st.divider()
    st.subheader("LLM Backend Provider")
    provider_choice = st.selectbox(
        "Provider",
        options=["demo", "gemini", "openai", "groq", "openrouter", "ollama"],
        format_func=lambda x: {
            "demo": "Demo Mode (Offline Realistic Simulator)",
            "gemini": "Google Gemini API (Interactions API)",
            "openai": "OpenAI API",
            "groq": "Groq (OpenAI-compatible)",
            "openrouter": "OpenRouter (OpenAI-compatible)",
            "ollama": "Local Ollama + Cloud Hybrid",
        }[x],
    )

    api_key_override = None
    fast_model_override = None
    strong_model_override = None

    if provider_choice != "demo":
        api_key_override = st.text_input(
            f"{provider_choice.upper()} API Key (optional if in .env)",
            type="password",
            placeholder="Paste key to run live API calls...",
        )
        default_fast = {
            "gemini": settings.gemini_fast_model,
            "openai": settings.openai_fast_model,
            "groq": settings.groq_fast_model,
            "openrouter": settings.openrouter_fast_model,
            "ollama": settings.ollama_fast_model,
        }[provider_choice]
        default_strong = {
            "gemini": settings.gemini_strong_model,
            "openai": settings.openai_strong_model,
            "groq": settings.groq_strong_model,
            "openrouter": settings.openrouter_strong_model,
            "ollama": settings.gemini_strong_model,
        }[provider_choice]
        fast_model_override = st.text_input("Fast Tier Model", value=default_fast)
        strong_model_override = st.text_input("Strong Tier Model", value=default_strong)

    simulate_delay = st.checkbox(
        "Simulate realistic tier delay (Demo Mode)",
        value=True,
        help="Adds proportional scaled delay in Demo Mode so you can feel the Fast vs. Frontier speed gap live.",
    )

    provider = build_provider(
        settings=settings,
        provider_override=provider_choice,
        api_key_override=api_key_override or None,
        fast_model_override=fast_model_override or None,
        strong_model_override=strong_model_override or None,
    )
    if provider_choice != "demo" and provider.provider_name == "demo":
        st.info("No API key detected for selected provider — running in Demo Mode until a key is entered.")

    fast_spec = provider.get_tier_spec("fast")
    strong_spec = provider.get_tier_spec("strong")
    st.caption(rf"**Fast:** `{fast_spec.model_id}` (\${fast_spec.input_cost_per_1m:.2f}/\${fast_spec.output_cost_per_1m:.2f} per 1M)")
    st.caption(rf"**Strong:** `{strong_spec.model_id}` (\${strong_spec.input_cost_per_1m:.2f}/\${strong_spec.output_cost_per_1m:.2f} per 1M)")

    if st.button("Reset Live Session Telemetry", use_container_width=True):
        st.session_state["tracker"].reset()
        st.rerun()

service = SmartRouterService(
    settings=settings,
    predictor=predictor,
    provider=provider,
    tracker=st.session_state["tracker"],
)

# =============================================================================
# Main Header
# =============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h2 style="margin:0;">⚡ Smart LLM Router — PyTorch Complexity-Aware AI Gateway</h2>
        <p style="margin:0.35rem 0 0 0; opacity:0.9;">
            Inspects every incoming prompt with a fine-tuned, temperature-calibrated <b>PyTorch DistilBERT</b> encoder (~15ms overhead)
            to route simple queries to a fast small model and complex reasoning queries to a frontier LLM.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_bench, tab_model, tab_api = st.tabs(
    [
        "🚀 Live Side-by-Side Demo",
        "📊 30-Query Benchmark",
        "🧠 PyTorch Model & Calibration",
        "🔌 OpenAI-Compatible Gateway",
    ]
)

# =============================================================================
# TAB 1: Live Side-by-Side Comparison
# =============================================================================
with tab_live:
    st.subheader("Try Real Prompts — Smart Router vs. Always-Frontier")

    quick_prompts = {
        "Simple · Factoid": "What is the capital of France?",
        "Simple · Translation": "Translate 'Good morning, how are you?' into Spanish.",
        "Simple · Definition": "What does HTTP stand for?",
        "Complex · Distributed Systems": "Design a distributed rate limiter supporting 100k requests/sec across multiple regions with eventual consistency trade-offs and Redis Lua script pseudocode.",
        "Complex · ML Systems": "Explain how FlashAttention reduces HBM memory I/O from O(N^2) to O(N) using tiling and online softmax rescaling, including the exact recurrence equations.",
        "Complex · Math Proof": "Prove by mathematical induction that for all integers n >= 1, the sum of the first n odd positive integers equals n^2, and explain where the inductive hypothesis is used.",
        "Complex · DB Debugging": "Debug this race condition: two async FastAPI workers read an account balance and update the row without SELECT FOR UPDATE. Compare Read Committed vs Serializable and write the exact fix.",
    }

    cols_q = st.columns(4)
    for idx, (label, text) in enumerate(quick_prompts.items()):
        if cols_q[idx % 4].button(label, use_container_width=True):
            st.session_state["prompt_input"] = text

    prompt_text = st.text_area(
        "Enter any user prompt:",
        key="prompt_input",
        height=105,
        placeholder="Ask a simple question or a complex multi-step reasoning/coding problem...",
    )

    run_col1, run_col2 = st.columns([2, 1])
    with run_col1:
        run_compare = st.button("⚡ Route & Compare Side-by-Side", type="primary", use_container_width=True)
    with run_col2:
        run_classify_only = st.button("🔍 Classify Only (Zero LLM Cost)", use_container_width=True)

    if run_classify_only and prompt_text.strip():
        dec = service.classify(prompt_text.strip(), threshold=threshold)
        badge = (
            '<span class="tier-badge-fast">FAST OPEN TIER</span>'
            if dec.tier == "fast"
            else '<span class="tier-badge-strong">STRONG FRONTIER TIER</span>'
        )
        st.markdown(f"**Decision:** {badge} &nbsp; | &nbsp; **Calibrated P(complex):** `{dec.complexity_score:.4f}` &nbsp; | &nbsp; **Router Latency:** `{dec.routing_latency_ms:.2f} ms`", unsafe_allow_html=True)
        st.caption(f"Detected cues: {', '.join(dec.detected_signals)} · Backend: {dec.model_backend}")

    if run_compare and prompt_text.strip():
        with st.spinner("Running PyTorch DistilBERT router and comparing tiers..."):
            comp = service.compare_side_by_side(
                prompt=prompt_text.strip(),
                threshold=threshold,
                simulate_latency=simulate_delay,
                record_telemetry=True,
            )
            st.session_state["last_comparison"] = comp

    comp = st.session_state.get("last_comparison")
    if comp is not None:
        dec = comp.decision
        st.divider()

        # Routing Decision Visual Header + Gauge
        g_col, info_col = st.columns([1.2, 2.2])
        with g_col:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=dec.complexity_score * 100.0,
                    number={"suffix": "%", "font": {"size": 28}},
                    delta={"reference": dec.threshold * 100.0, "suffix": "% vs thr"},
                    title={"text": "Calibrated Complexity P(complex)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#7c3aed" if dec.tier == "strong" else "#10b981"},
                        "threshold": {
                            "line": {"color": "#f59e0b", "width": 4},
                            "thickness": 0.85,
                            "value": dec.threshold * 100.0,
                        },
                        "steps": [
                            {"range": [0, dec.threshold * 100.0], "color": "rgba(16,185,129,0.18)"},
                            {"range": [dec.threshold * 100.0, 100], "color": "rgba(124,58,237,0.18)"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=220, margin=dict(l=20, r=20, t=45, b=10))
            st.plotly_chart(gauge, use_container_width=True)

        with info_col:
            badge_html = (
                '<span class="tier-badge-fast">ROUTED → FAST SMALL MODEL</span>'
                if dec.tier == "fast"
                else '<span class="tier-badge-strong">ROUTED → STRONG FRONTIER LLM</span>'
            )
            st.markdown(f"### Routing Decision: {badge_html}", unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cost Savings", f"{comp.cost_savings_pct:.1f}%", f"-${comp.cost_saved_usd:.6f}")
            m2.metric("Speedup", f"{comp.latency_speedup_x:.2f}x", f"-{max(0.0, comp.latency_saved_ms):.0f} ms")
            m3.metric("Router Overhead", f"{dec.routing_latency_ms:.1f} ms", f"T={dec.temperature:.2f}")
            m4.metric("Confidence", f"{dec.confidence * 100:.1f}%", f"thr={dec.threshold:.2f}")
            st.caption(
                f"**Encoder:** {dec.model_backend} · **Signals:** `{', '.join(dec.detected_signals)}` · "
                f"**Mode:** {'Simulated Demo' if comp.routed_response.is_simulated else 'Live API'}"
            )

        # Side-by-Side Response Cards
        left_c, right_c = st.columns(2)
        with left_c:
            with st.container(border=True):
                st.markdown(f"#### ⚡ Smart Router Output (`{comp.routed_response.display_name}`)")
                st.caption(
                    f"Total Latency: **{comp.routed_total_latency_ms:.1f} ms** "
                    f"(Router {dec.routing_latency_ms:.1f}ms + LLM {comp.routed_response.latency_ms:.1f}ms) · "
                    f"Cost: **${comp.routed_response.cost_usd:.6f}** · "
                    f"Tokens: **{comp.routed_response.input_tokens} in / {comp.routed_response.output_tokens} out**"
                )
                st.markdown(comp.routed_response.text)

        with right_c:
            with st.container(border=True):
                reused_note = " *(reused — router escalated to frontier)*" if comp.reused_frontier_call else ""
                st.markdown(f"#### 🏛️ Always-Frontier Baseline (`{comp.baseline_response.display_name}`){reused_note}")
                st.caption(
                    f"Total Latency: **{comp.baseline_latency_ms:.1f} ms** · "
                    f"Cost: **${comp.baseline_response.cost_usd:.6f}** · "
                    f"Tokens: **{comp.baseline_response.input_tokens} in / {comp.baseline_response.output_tokens} out**"
                )
                st.markdown(comp.baseline_response.text)

    # Cumulative Live Session Telemetry
    summary = service.tracker.summary()
    if summary["total_requests"] > 0:
        st.divider()
        st.subheader("📈 Live Session Telemetry")
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Requests Routed", summary["total_requests"], f"{summary['fast_share_pct']}% Fast")
        t2.metric("Session Cost Savings", f"{summary['cost_savings_pct']:.1f}%", f"-${summary['cost_saved_usd']:.5f}")
        t3.metric("Avg Speedup", f"{summary['latency_speedup_x']:.2f}x", f"{summary['avg_routed_latency_ms']:.0f}ms vs {summary['avg_baseline_latency_ms']:.0f}ms")
        t4.metric("Avg DistilBERT Overhead", f"{summary['avg_routing_overhead_ms']:.1f} ms")
        t5.metric("Est. Quality Retention", f"{summary['est_quality_retention_pct']:.2f}%")

        recent_df = pd.DataFrame(service.tracker.recent(limit=15))
        if not recent_df.empty:
            st.dataframe(
                recent_df[
                    [
                        "prompt_preview",
                        "tier",
                        "model_id",
                        "complexity_score",
                        "routing_overhead_ms",
                        "routed_latency_ms",
                        "baseline_latency_ms",
                        "routed_cost_usd",
                        "baseline_cost_usd",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

# =============================================================================
# TAB 2: 30-Query Production Benchmark
# =============================================================================
with tab_bench:
    st.subheader("Production Workload Benchmark (67% Simple / 33% Complex)")
    st.write(
        "Evaluates 30 unseen production prompts spanning factoid QA, translation, classification, "
        "system design, math proofs, FlashAttention derivations, algorithms, and SQL analytics "
        "using the live PyTorch DistilBERT router at your current sidebar threshold."
    )

    if st.button("▶ Run 30-Query Side-by-Side Benchmark", type="primary"):
        with st.spinner("Executing 30-query benchmark through PyTorch DistilBERT router..."):
            st.session_state["benchmark_result"] = run_workload_benchmark(
                service=service,
                threshold=threshold,
                simulate_latency=False,
            )

    bench = st.session_state.get("benchmark_result")
    if bench is not None:
        st.success(
            f"**Headline Demo Result ({bench.provider.upper()} | threshold={bench.threshold}):** "
            f"**{bench.cost_savings_pct:.1f}% lower token cost** & **{bench.latency_speedup_x:.2f}× faster average latency** "
            f"with **{bench.quality_drop_pct:.2f}% quality drop** ({bench.quality_retention_pct:.2f}% quality retained)!"
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Cost Reduction", f"{bench.cost_savings_pct:.1f}%", f"${bench.total_routed_cost_usd:.5f} vs ${bench.total_baseline_cost_usd:.5f}")
        k2.metric("Latency Speedup", f"{bench.latency_speedup_x:.2f}x", f"{bench.avg_routed_latency_ms:.0f}ms vs {bench.avg_baseline_latency_ms:.0f}ms")
        k3.metric("Quality Retained", f"{bench.quality_retention_pct:.2f}%", f"-{bench.quality_drop_pct:.2f}% drop")
        k4.metric("Routing Accuracy", f"{bench.routing_accuracy_pct:.1f}%", f"{bench.fast_routed_pct:.0f}% Fast / {bench.strong_routed_pct:.0f}% Strong")
        k5.metric("Median Router Overhead", f"{bench.median_routing_overhead_ms:.2f} ms", "PyTorch CPU")

        df_b = pd.DataFrame(bench.rows)

        c1, c2 = st.columns(2)
        with c1:
            fig_cost = go.Figure(
                data=[
                    go.Bar(
                        name="Total Workload Cost (USD)",
                        x=["Always-Frontier Baseline", "Smart LLM Router"],
                        y=[bench.total_baseline_cost_usd, bench.total_routed_cost_usd],
                        marker_color=["#6366f1", "#10b981"],
                        text=[f"${bench.total_baseline_cost_usd:.5f}", f"${bench.total_routed_cost_usd:.5f}"],
                        textposition="auto",
                    )
                ]
            )
            fig_cost.update_layout(title="Total Token Cost: Always-Frontier vs. Smart Router", yaxis_title="USD", height=340)
            st.plotly_chart(fig_cost, use_container_width=True)

        with c2:
            fig_lat = go.Figure(
                data=[
                    go.Bar(
                        name="Average Latency (ms)",
                        x=["Always-Frontier Baseline", "Smart LLM Router (incl. DistilBERT)"],
                        y=[bench.avg_baseline_latency_ms, bench.avg_routed_latency_ms],
                        marker_color=["#6366f1", "#10b981"],
                        text=[f"{bench.avg_baseline_latency_ms:.0f} ms", f"{bench.avg_routed_latency_ms:.0f} ms"],
                        textposition="auto",
                    )
                ]
            )
            fig_lat.update_layout(title="Average End-to-End Latency", yaxis_title="Milliseconds", height=340)
            st.plotly_chart(fig_lat, use_container_width=True)

        fig_dist = px.histogram(
            df_b,
            x="complexity_score",
            color="ground_truth",
            nbins=20,
            barmode="overlay",
            color_discrete_map={"simple": "#10b981", "complex": "#7c3aed"},
            title="Calibrated Complexity Score Separation (Simple vs. Complex Prompts)",
            labels={"complexity_score": "P(complex)", "ground_truth": "Ground Truth"},
        )
        fig_dist.add_vline(x=bench.threshold, line_dash="dash", line_color="#f59e0b", annotation_text=f"Threshold {bench.threshold:.2f}")
        fig_dist.update_layout(height=340)
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("#### Detailed Per-Prompt Routing Decisions")
        st.dataframe(
            df_b[
                [
                    "category",
                    "prompt",
                    "ground_truth",
                    "routed_tier",
                    "correct_route",
                    "complexity_score",
                    "routing_overhead_ms",
                    "routed_latency_ms",
                    "baseline_latency_ms",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

# =============================================================================
# TAB 3: PyTorch Model & Calibration Analytics
# =============================================================================
with tab_model:
    st.subheader("PyTorch DistilBERT Router Training, Evaluation & Calibration")
    report = predictor.eval_report
    if not report:
        report_path = DEFAULT_MODEL_DIR / "eval_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))

    if not report:
        st.info("No `eval_report.json` found yet. Run `python -m src.router_model.train` to train and generate evaluation metrics.")
    else:
        tm = report["test_metrics"]
        cal = report["calibration"]
        ds = report["dataset"]

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Held-Out Accuracy", f"{tm['accuracy'] * 100:.2f}%")
        r2.metric("F1 Score", f"{tm['f1'] * 100:.2f}%")
        r3.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")
        r4.metric("Calibrated Temp T", f"{cal['temperature']:.3f}", f"Test ECE: {cal['test_ece_after']:.4f}")
        r5.metric("Median CPU Latency", f"{tm['median_inference_ms']:.2f} ms", f"{report['trainable_params'] / 1e6:.1f}M trained params")

        st.caption(
            f"Encoder: `{report['encoder_name']}` · Train/Val/Test: `{ds['train_size']}/{ds['val_size']}/{ds['test_size']}` · "
            f"Sources: `{ds['source_counts']}` · Trained in `{report['training_seconds']}s` on `{report['device']}`"
        )

        # Pareto Frontier + Reliability Diagram
        p_col, rel_col = st.columns(2)
        with p_col:
            sweep_df = pd.DataFrame(report["threshold_sweep"])
            fig_pareto = px.line(
                sweep_df,
                x="cost_savings_pct",
                y="quality_retention_pct",
                hover_data=["threshold", "latency_speedup_x", "f1", "fast_route_pct"],
                markers=True,
                title="Cost vs. Quality Pareto Frontier (Held-Out Test Set)",
                labels={"cost_savings_pct": "Cost Savings (%)", "quality_retention_pct": "Quality Retention (%)"},
            )
            # Highlight nearest point to current sidebar threshold
            nearest = sweep_df.iloc[(sweep_df["threshold"] - threshold).abs().argsort()[:1]]
            fig_pareto.add_trace(
                go.Scatter(
                    x=nearest["cost_savings_pct"],
                    y=nearest["quality_retention_pct"],
                    mode="markers+text",
                    marker=dict(size=14, color="#f59e0b", symbol="star"),
                    text=[f"Current thr={nearest['threshold'].values[0]:.2f}"],
                    textposition="bottom left",
                    name="Active Threshold",
                )
            )
            fig_pareto.update_layout(height=360)
            st.plotly_chart(fig_pareto, use_container_width=True)

        with rel_col:
            rel_df = pd.DataFrame(cal["reliability_bins"])
            fig_rel = go.Figure()
            fig_rel.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Perfect Calibration")
            )
            if not rel_df.empty:
                fig_rel.add_trace(
                    go.Scatter(
                        x=rel_df["mean_predicted_prob"],
                        y=rel_df["actual_positive_rate"],
                        mode="lines+markers",
                        marker=dict(size=10, color="#10b981"),
                        name=f"Calibrated Model (ECE={cal['test_ece_after']:.4f})",
                    )
                )
            fig_rel.update_layout(
                title="Temperature-Scaled Reliability Diagram",
                xaxis_title="Predicted P(complex)",
                yaxis_title="Observed Fraction Complex",
                height=360,
            )
            st.plotly_chart(fig_rel, use_container_width=True)

        # Training Curve + Confusion Matrix
        hist_col, cm_col = st.columns(2)
        with hist_col:
            hist_df = pd.DataFrame(report["history"])
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss"))
            fig_hist.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_f1"], mode="lines+markers", name="Val F1"))
            fig_hist.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["val_roc_auc"], mode="lines+markers", name="Val ROC-AUC"))
            fig_hist.update_layout(title="Fine-Tuning Progression Across Epochs", xaxis_title="Epoch", height=340)
            st.plotly_chart(fig_hist, use_container_width=True)

        with cm_col:
            cm = tm["confusion_matrix"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: Simple (Fast)", "Pred: Complex (Strong)"],
                y=["True: Simple", "True: Complex"],
                color_continuous_scale="Blues",
                title="Held-Out Test Confusion Matrix",
            )
            fig_cm.update_layout(height=340)
            st.plotly_chart(fig_cm, use_container_width=True)

# =============================================================================
# TAB 4: OpenAI-Compatible Gateway API Docs
# =============================================================================
with tab_api:
    st.subheader("Drop-in OpenAI-Compatible FastAPI Routing Gateway")
    st.write(
        "Point any OpenAI SDK client or microservice to `http://127.0.0.1:8000/v1` with `model='smart-router'` "
        "to gain transparent complexity-based routing and observability headers (`X-Router-Tier`, `X-Router-Cost-Savings-Pct`)."
    )

    st.markdown("**Start the FastAPI Gateway:**")
    st.code("uvicorn src.gateway.app:app --host 127.0.0.1 --port 8000", language="bash")

    st.markdown("**Drop-in Python OpenAI SDK Client:**")
    st.code(
        """from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed-locally")

resp = client.chat.completions.create(
    model="smart-router",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(resp.model, "->", resp.choices[0].message.content)
""",
        language="python",
    )

    st.markdown("**Inspect Routing Decision via REST (`POST /v1/route`):**")
    st.code(
        """curl -X POST http://127.0.0.1:8000/v1/route \\
  -H "Content-Type: application/json" \\
  -d '{"prompt": "Prove by induction that the sum of the first n odd integers is n^2.", "threshold": 0.55}'
""",
        language="bash",
    )
