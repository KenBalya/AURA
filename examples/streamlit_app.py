from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import streamlit as st


# =============================================================================
# Project path setup
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from aura.core.config import AuraConfig, GraphConfig
from aura.generation.answer_generator import AnswerGenerator
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.pipelines.online_query_pipeline import OnlineQueryPipeline
from aura.retrieval.ir_resolver import IRResolver
from aura.retrieval.strategies.full_procedure_graph_retriever import (
    FullProcedureGraphRetrievalStrategy,
)
from aura.retrieval.strategies.llm_ir_resolver import LLMIRResolverStrategy
from aura.storage.repositories import ProcedureRepository
from aura.storage.strategies.neo4j_graph_store import Neo4jGraphStore


# =============================================================================
# Pipeline bootstrap
# =============================================================================

@st.cache_resource
def build_pipeline():
    config = AuraConfig.from_env()


    graph_store = Neo4jGraphStore(config.graph)
    repository = ProcedureRepository(graph_store)
    invoker = OpenRouterChatInvoker(config.openrouter)

    ir_resolver = IRResolver(
        repository=repository,
        strategy=LLMIRResolverStrategy(
            invoker=invoker,
            model=config.models.ir_resolver_model,
        ),
    )

    retriever = FullProcedureGraphRetrievalStrategy(repository=repository)

    answer_generator = AnswerGenerator(
        invoker=invoker,
        model=config.models.generation_model,
    )

    pipeline = OnlineQueryPipeline(
        ir_resolver=ir_resolver,
        retriever=retriever,
        answer_generator=answer_generator,
        repository=repository,
    )

    return {
        "config": config,
        "pipeline": pipeline,
        "graph_store": graph_store,
    }


def run_aura_query(
    query: str,
    debug: bool,
    limit_from_entities: int,
    use_intent_classifier: bool,
) -> Dict[str, Any]:
    app = build_pipeline()
    config = app["config"]
    pipeline = app["pipeline"]

    result = pipeline.run(
        query,
        generation_model=config.models.generation_model,
        ir_resolver_model=config.models.ir_resolver_model,
        debug=debug,
        limit_from_entities=limit_from_entities,
        use_intent_classifier=use_intent_classifier,
    )

    return result


# =============================================================================
# UI helpers
# =============================================================================

def render_ir(ir: Dict[str, Any]):
    st.subheader("Resolved IR")

    intent = ir.get("intent", "-")
    confidence = ir.get("confidence", "-")
    procedure_scope = ir.get("procedure_scope", "-")
    answer_style = ir.get("answer_style", "-")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Intent", intent)
    col2.metric("Confidence", confidence)
    col3.metric("Scope", procedure_scope)
    col4.metric("Answer Style", answer_style)

    with st.expander("View full IR JSON", expanded=False):
        st.json(ir)


def render_evidence_rows(context_rows: list[Dict[str, Any]]):
    st.subheader("Retrieved Evidence")

    if not context_rows:
        st.info("No evidence rows retrieved.")
        return

    for row in context_rows:
        step_idx = row.get("step_idx", "-")
        video = row.get("video", "-")
        t0 = row.get("t0", "-")
        t1 = row.get("t1", "-")
        instruction = row.get("instruction", "")
        caption = row.get("caption", "")
        speech = row.get("speech", "")
        summary = row.get("procedure_summary", "")
        bound_entities = row.get("bound_entities", [])

        title = f"Step {step_idx} — {video} @ {t0}–{t1}"

        with st.expander(title, expanded=False):
            if summary:
                st.markdown("**Procedure Summary**")
                st.write(summary)

            st.markdown("**Instruction**")
            st.write(instruction)

            st.markdown("**Speech**")
            st.write(speech)

            st.markdown("**Caption**")
            st.write(caption)

            if bound_entities:
                st.markdown("**Bound Entities**")
                st.dataframe(bound_entities, use_container_width=True)


def render_result(result: Dict[str, Any], show_debug: bool):
    answer = result.get("answer", "")

    st.subheader("Final Answer")
    st.markdown(answer)

    if show_debug:
        st.divider()

        ir = result.get("ir", {})
        context_rows = result.get("context_rows", [])

        render_ir(ir)
        st.divider()
        render_evidence_rows(context_rows)

        st.divider()
        with st.expander("Raw Result JSON", expanded=False):
            st.json(result)


# =============================================================================
# Streamlit app
# =============================================================================

st.set_page_config(
    page_title="AURA Demo",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 AURA Demo")
st.caption("Adaptive Universal Retrieval & Augmentation — Online Query Interface")

with st.sidebar:
    st.header("Settings")

    debug = st.toggle("Debug mode", value=True)
    show_debug_panels = st.toggle("Show IR / Evidence / JSON", value=True)

    use_intent_classifier = st.toggle(
        "Use intent-routed generation",
        value=False,
        help=(
            "OFF = use baseline-style prompt with NS retrieval. "
            "ON = use intent-specific routed prompt."
        ),
    )

    if use_intent_classifier:
        st.success("Generation mode: NS intent-routed prompt")
    else:
        st.info("Generation mode: baseline-style prompt")

    limit_from_entities = st.slider(
        "Entity retrieval limit",
        min_value=5,
        max_value=100,
        value=50,
        step=5,
    )

    st.divider()

    st.markdown("### Example Queries")

    example_queries = [
        "Bagaimana cara membersihkan die roller printer?",
        "Apa langkah setelah membuka Guard Printer Cover?",
        "Alat atau material apa yang digunakan untuk membersihkan die roller?",
        "Di menit berapa die roller dibersihkan?",
        "Apakah garniture tape baru dapat langsung dipasang setelah yang lama dilepas?",
    ]

    selected_example = st.selectbox(
        "Choose example",
        options=[""] + example_queries,
    )


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


default_query = selected_example if selected_example else None

query = st.chat_input("Ask AURA...")

if default_query and st.sidebar.button("Run selected example"):
    query = default_query


if query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": query,
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Running AURA pipeline..."):
            try:
                result = run_aura_query(
                    query=query,
                    debug=debug,
                    limit_from_entities=limit_from_entities,
                    use_intent_classifier=use_intent_classifier,
                )

                answer = result.get("answer", "")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )

                render_result(
                    result=result,
                    show_debug=show_debug_panels,
                )

            except Exception as e:
                error_message = f"Pipeline error: `{type(e).__name__}: {e}`"
                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                    }
                )