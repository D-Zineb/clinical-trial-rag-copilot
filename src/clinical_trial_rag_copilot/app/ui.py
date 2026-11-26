import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Oncology Clinical Trial & Pharmacology GraphRAG",
    page_icon=":material/biotech:",
    layout="wide",
)

@st.cache_resource
def get_copilot():
    """Cache the GraphRAG copilot instance."""
    from clinical_trial_rag_copilot.agent.copilot import ClinicalGraphRAGCopilot

    return ClinicalGraphRAGCopilot()


@st.cache_data(ttl=300)
def get_graph_stats():
    """Fetch live counts of nodes and relationships from Neo4j."""
    try:
        from clinical_trial_rag_copilot.graph.connection import get_db

        db = get_db()
        if not db.is_connected:
            return {}, {}
        with db.driver.session() as session:
            node_res = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY count DESC"
            )
            node_counts = {r["label"]: r["count"] for r in node_res}

            rel_res = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS count ORDER BY count DESC"
            )
            rel_counts = {r["rel"]: r["count"] for r in rel_res}
            return node_counts, rel_counts
    except Exception:
        return {}, {}


EXAMPLES = {
    "Osimertinib trials": "Which clinical trials evaluate Osimertinib targeting EGFR in patients with Non-Small Cell Lung Cancer?",
    "Study endpoints": "What study arms test Gefitinib in lung cancer and what are the primary endpoints?",
    "Resistance & adverse effects": "What research papers report resistance or adverse effects for EGFR-targeted lung cancer drugs?",
    "Erlotinib or afatinib": "Find lung cancer trials testing Erlotinib or Afatinib.",
}


def choose_example(question):
    st.session_state.question = question


st.html("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 70rem; padding-top: 2.5rem;}
.masthead {
    position: relative; isolation: isolate; overflow: hidden;
    padding: clamp(1.6rem, 4vw, 3.2rem); border-radius: 18px;
    background: #123e3c; color: #f9f7ee; margin-bottom: .6rem;
}
.masthead h1 {font: 500 clamp(2.65rem, 5vw, 4.7rem)/1.02 Georgia, serif;
    letter-spacing: -.045em; color: inherit; padding: 0; margin: 0 0 .85rem;}
.masthead p {margin: 0; color: #d4e6dd; font-size: 1rem; max-width: 32rem;}
.contours {position: absolute; z-index: -1; width: 19rem; height: 22rem;
    right: -3rem; top: -7rem; border-radius: 47% 60% 40% 65%;
    transform: rotate(32deg); color: #76aa96; opacity: .45;
    border: 1px solid; box-shadow: 0 0 0 14px #123e3c, 0 0 0 15px,
    0 0 0 31px #123e3c, 0 0 0 32px, 0 0 0 51px #123e3c, 0 0 0 52px,
    0 0 0 74px #123e3c, 0 0 0 75px, 0 0 0 100px #123e3c, 0 0 0 101px;}
@media (max-width: 900px) {.contours {right: -12rem; opacity: .22;}}
@media (max-width: 600px) {[data-testid="stMainBlockContainer"] {padding: 1.5rem 1rem;}}
</style>
<section class="masthead">
<div class="contours" aria-hidden="true"></div>
<h1>Oncology copilot</h1>
<p>Explore clinical trials, drug targets, and the research that connects them.</p>
</section>
""")

with st.sidebar:
    st.header("Research settings")
    top_k = st.slider("Retrieval depth", min_value=3, max_value=12, value=6,
                      help="Number of results requested for retrieval.")
    st.caption("Embedding provider")
    st.text(os.getenv("EMBEDDING_PROVIDER", "fastembed"))
    st.caption("Index namespace")
    st.text(os.getenv("PINECONE_NAMESPACE", "default"))
    st.divider()
    st.subheader("Knowledge graph")
    st.caption("Neo4j AuraDB · Pinecone vector index")
    st.caption("Research cutoff · June 2024 onward")
    show_graph_stats = st.checkbox("Load live graph statistics", value=False)
    if show_graph_stats:
        node_counts, rel_counts = get_graph_stats()
        if node_counts:
            metrics = [
                ("Trials", node_counts.get("Trial", 0)),
                ("Study arms", node_counts.get("ArmGroup", 0)),
                ("Drugs", node_counts.get("Drug", 0)),
                ("Target genes", node_counts.get("Gene", 0)),
                ("PubMed papers", node_counts.get("Paper", 0)),
                ("Relationships", sum(rel_counts.values())),
            ]
            columns = st.columns(2)
            for index, (label, count) in enumerate(metrics):
                columns[index % 2].metric(label, f"{count:,}")
        else:
            st.warning("Graph statistics are unavailable.")

st.session_state.setdefault("question", next(iter(EXAMPLES.values())))
with st.container(border=True):
    st.subheader("Ask a research question")
    user_query = st.text_area("Research question", key="question", height=110,
                              label_visibility="collapsed")
    ask_button = st.button("Analyze question", icon=":material/arrow_forward:",
                           type="primary", disabled=not user_query.strip())

st.caption("Try an example")
columns = st.columns(2)
for index, (label, question) in enumerate(EXAMPLES.items()):
    columns[index % 2].button(label, on_click=choose_example, args=(question,),
                              use_container_width=True)

if ask_button:
    with st.spinner("Searching the graph and literature, then checking the answer…"):
        try:
            copilot = get_copilot()
            answer = copilot.ask(user_query, top_k=top_k, capture_evaluation=True)
            st.session_state.last_result = (user_query, answer)
        except Exception as exc:
            st.error("Analysis failed. Check the configured services.")
            st.exception(exc)
            st.stop()

if "last_result" in st.session_state:
    question, ans = st.session_state.last_result
    st.divider()
    st.subheader("Research answer")
    st.text(question)
    if ans.guardrail_status == "PASSED":
        count = len(ans.verified_trials)
        st.success(f"Graph check passed · {count} confirmed trial{'s' if count != 1 else ''}")
    else:
        st.warning(f"Guardrail status · {ans.guardrail_status}")

    tab_ans, tab_plan, tab_guardrail, tab_graph, tab_chunks = st.tabs([
        "Answer", "Query plan", "Verification", "Graph paths", "Source evidence",
    ])
    with tab_ans:
        st.markdown(ans.answer)

    with tab_plan:
        if ans.query_plan:
            st.json(ans.query_plan.model_dump())
        else:
            st.info("No query plan was recorded.")

    with tab_guardrail:
        st.subheader("Graph verification")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown("#### Confirmed trial identifiers")
            if ans.verified_trials:
                for t in ans.verified_trials:
                    st.success(f"✔ **{t}**: Verified in Neo4j AuraDB (`(:Trial {{nct_id: '{t}'}})` )")
            else:
                st.info("No specific NCT IDs cited in answer.")
        with col_g2:
            st.markdown("#### Confirmed drug–gene interactions")
            if ans.verified_interactions:
                for i in ans.verified_interactions:
                    st.success(f"✔ **{i['drug']}** $\\rightarrow$ **{i['gene']}** (Edge: `[:INHIBITS {{action: '{i['action']}'}}]`)")
            else:
                st.info("No specific drug-gene edges cited.")

    with tab_graph:
        st.subheader("Retrieved graph paths")
        st.write("Cross-database links discovered via multi-hop Cypher queries:")
        st.json({
            "retrieved_ncts": ans.retrieved_ncts,
            "retrieved_pmids": ans.retrieved_pmids,
            "verified_interactions": ans.verified_interactions,
        })

    with tab_chunks:
        st.subheader("Retrieved evidence")
        if ans.retrieved_ncts:
            st.table({
                "Rank": list(range(1, len(ans.retrieved_ncts) + 1)),
                "Trial identifier": ans.retrieved_ncts,
            })
        else:
            st.caption("No trial identifiers were retrieved.")
        if ans.evaluation_sample:
            contexts = ans.evaluation_sample.get("retrieved_contexts") or []
            if contexts:
                with st.expander("View evidence supplied to the model"):
                    for context in contexts:
                        st.text(context)
