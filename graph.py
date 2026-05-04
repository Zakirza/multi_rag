"""
graph.py
--------
LangGraph Orchestrator-Worker pattern.

Flow:
    START
      ↓
   fast_check          ← heuristic: single vs multi-domain?
      ↓
   planner             ← LLM decomposes query into tasks[]
      ↓
   validate_plan       ← sanitize domains, dedupe, fallback
      ↓  (Send API fans out per task)
   domain_agent        ← parallel FAISS RAG per (query, domain)
      ↓  (all results merged via operator.add)
   aggregator          ← synthesize + cite page references
      ↓
    END
"""

import json
import operator
from typing import TypedDict, Annotated

from langgraph.graph  import StateGraph, START, END
from langgraph.types  import Send
from langchain_ollama import ChatOllama

from agents import run_domain_agent, AVAILABLE_DOMAINS

# ── LLM (shared) ───────────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = "http://localhost:11434"
CLASSIFIER_MODEL = "qwen2.5:7b-instruct"

def get_llm():
    return ChatOllama(
        model=CLASSIFIER_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )


# ── State definitions ──────────────────────────────────────────────────────────

class TaskItem(TypedDict):
    """One sub-task produced by the planner."""
    id:     int
    query:  str       # sub-question for this domain
    domain: str       # which domain agent to call


class AgentResult(TypedDict):
    """Result returned by a single domain agent."""
    task_id:    int
    domain:     str
    query:      str
    answer:     str
    inline_ref: str   # e.g. "guide.pdf, Page 3, 7"
    thinking:   str
    sources:    list  # [{page, source, snippet}]
    status:     str


class GraphState(TypedDict):
    """Shared state flowing through the full graph."""
    original_query : str
    is_multi        : bool                              # fast-check result
    tasks           : list[TaskItem]                    # planner output
    agent_results   : Annotated[list[AgentResult], operator.add]   # parallel-safe merge
    final_answer    : str
    final_thinking  : str                              # aggregated thinking steps
    citations       : list                             # [{domain, page, source, snippet}]


class WorkerState(TypedDict):
    """State passed to each parallel worker via Send."""
    task:          TaskItem
    agent_results: Annotated[list[AgentResult], operator.add]


# ── Node 1: Fast Check ─────────────────────────────────────────────────────────
MULTI_SIGNALS = [
    " and ", " also ", " as well as ", " both ", " additionally ",
    "?", "what about", "how about", " plus ", " along with ",
]

def fast_check_node(state: GraphState) -> GraphState:
    """
    Cheap heuristic — does the query look multi-domain?
    Avoids LLM planner cost for obvious single-domain queries.
    """
    q        = state["original_query"].lower()
    is_multi = sum(1 for s in MULTI_SIGNALS if s in q) >= 2 or q.count("?") >= 2

    print(f"\n⚡ Fast-check → {'MULTI-domain' if is_multi else 'single-domain'}")
    return {**state, "is_multi": is_multi}


# ── Node 2: Planner (LLM) ─────────────────────────────────────────────────────
def planner_node(state: GraphState) -> GraphState:
    """
    LLM decomposes the user query into sub-tasks, each mapped to a domain.
    Handles multi-question inputs and cross-domain questions.
    """
    query = state["original_query"]
    llm   = get_llm()

    prompt = f"""You are a query planner for a multi-domain RAG system.

Available domains: {AVAILABLE_DOMAINS}
- medical : health, diseases, treatments, symptoms, diagnosis, medicine
- legal   : laws, contracts, rights, court, legal procedures, compliance
- tax     : taxes, deductions, filings, income tax, GST, tax returns

Your task:
1. Identify if there are MULTIPLE distinct questions (even if written as one sentence).
2. Split them into individual sub-questions.
3. Map each sub-question to the most relevant domain(s).
4. If a question spans two domains, create TWO tasks (one per domain).

User Query: "{query}"

Return ONLY valid JSON — no explanation, no markdown fences:
{{
  "tasks": [
    {{"id": 0, "query": "exact sub-question here", "domain": "medical"}},
    {{"id": 1, "query": "exact sub-question here", "domain": "legal"}},
    {{"id": 2, "query": "exact sub-question here", "domain": "tax"}}
  ]
}}
"""

    response = llm.invoke(prompt).content.strip()

    # Strip accidental markdown code fences
    response = response.strip("```json").strip("```").strip()

    try:
        parsed = json.loads(response)
        tasks  = parsed.get("tasks", [])
    except json.JSONDecodeError:
        # Fallback: treat entire query as single-domain (classify below)
        print("  ⚠️  Planner JSON parse failed — falling back to single task")
        tasks = [{"id": 0, "query": query, "domain": "medical"}]

    print(f"\n📋 Planner → {len(tasks)} task(s):")
    for t in tasks:
        print(f"   Task {t['id']}: [{t['domain'].upper()}] {t['query'][:60]}...")

    return {**state, "tasks": tasks}


def single_domain_planner_node(state: GraphState) -> GraphState:
    """
    Lightweight planner for single-domain queries.
    Uses classifier (not full decomposer) to pick one domain.
    """
    query = state["original_query"]
    llm   = get_llm()

    prompt = f"""Classify this query into exactly one of: {AVAILABLE_DOMAINS}
Respond with ONLY one word.

Query: {query}
Domain:"""

    domain = llm.invoke(prompt).content.strip().lower()
    if domain not in AVAILABLE_DOMAINS:
        domain = "medical"

    print(f"\n🔍 Single-domain classifier → [{domain.upper()}]")
    tasks = [{"id": 0, "query": query, "domain": domain}]
    return {**state, "tasks": tasks}


# ── Node 3: Validate Plan ─────────────────────────────────────────────────────
def validate_plan_node(state: GraphState) -> GraphState:
    """
    Sanitize planner output:
    - Remove tasks with invalid domains
    - Deduplicate identical (query, domain) pairs
    - Fallback if nothing valid remains
    """
    tasks = state.get("tasks", [])
    seen  = set()
    valid = []

    for t in tasks:
        domain = str(t.get("domain", "")).lower().strip()
        query  = str(t.get("query", "")).strip()

        if domain not in AVAILABLE_DOMAINS:
            print(f"  ⚠️  Skipping unknown domain: '{domain}'")
            continue
        if not query:
            continue

        key = (query[:80], domain)
        if key in seen:
            print(f"  ⚠️  Deduplicating task: [{domain}] {query[:40]}...")
            continue

        seen.add(key)
        valid.append({"id": len(valid), "query": query, "domain": domain})

    # Hard fallback
    if not valid:
        print("  ⚠️  No valid tasks — fallback to full query as medical")
        valid = [{"id": 0, "query": state["original_query"], "domain": "medical"}]

    print(f"\n✅ Validated plan: {len(valid)} task(s)")
    return {**state, "tasks": valid}


# ── Node 4: Domain Agent (Worker) ─────────────────────────────────────────────
def domain_agent_node(state: WorkerState) -> WorkerState:
    """
    Worker node — runs one domain RAG agent for one task.
    Spawned in parallel by Send API.
    """
    task   = state["task"]
    domain = task["domain"]
    query  = task["query"]

    print(f"  🤖 [{domain.upper()}] agent running: {query[:50]}...")

    result = run_domain_agent(domain, query)

    agent_result: AgentResult = {
        "task_id":    task["id"],
        "domain":     domain,
        "query":      query,
        "answer":     result["answer"],
        "inline_ref": result.get("inline_ref", ""),
        "thinking":   result["thinking"],
        "sources":    result["sources"],
        "status":     result["status"],
    }

    # operator.add will merge this list into parent state
    return {"agent_results": [agent_result]}


# ── Node 5: Aggregator ─────────────────────────────────────────────────────────
def aggregator_node(state: GraphState) -> GraphState:
    """
    Synthesizes all agent answers into one coherent final response.
    Builds citations from page metadata.
    """
    results = sorted(state["agent_results"], key=lambda r: r["task_id"])
    llm     = get_llm()

    # Build context for aggregator LLM
    context_parts = []
    all_citations = []
    all_thinking  = []

    for r in results:
        inline_ref = r.get("inline_ref", "")
        ref_note   = f" (ref: {inline_ref})" if inline_ref else ""
        context_parts.append(
            f"--- [{r['domain'].upper()} Agent] ---\n"
            f"Sub-question: {r['query']}\n"
            f"Answer: {r['answer']}{ref_note}"
        )
        if r.get("thinking"):
            all_thinking.append(f"[{r['domain'].upper()}] {r['thinking']}")

        # Collect citations from inline_ref string  e.g. "guide.pdf, Page 3, 7"
        if inline_ref:
            # Parse pages out of "filename.pdf, Page 3, 7, 12"
            parts_ref = inline_ref.split(",")
            src_name  = parts_ref[0].strip()
            pages     = [p.strip().replace("Page","").strip() for p in parts_ref[1:]]
            for pg in pages:
                if pg:
                    all_citations.append({
                        "domain": r["domain"],
                        "page":   pg,
                        "source": src_name,
                        "snippet": "",
                    })
        else:
            # Fall back to FAISS metadata sources
            for src in r.get("sources", []):
                all_citations.append({
                    "domain":  r["domain"],
                    "page":    src["page"],
                    "source":  src["source"],
                    "snippet": src["snippet"],
                })

    context = "\n\n".join(context_parts)

    prompt = f"""You are a synthesis expert. Multiple specialized AI agents answered parts of a user's question.

Original question: "{state['original_query']}"

Agent responses:
{context}

Instructions:
1. Combine all answers into ONE clear, well-structured response.
2. Address every sub-question the user asked.
3. If agents gave complementary answers, weave them together naturally.
4. Do NOT add a References section — references are handled separately.
5. Be concise but complete.
"""

    final_answer  = llm.invoke(prompt).content.strip()
    final_thinking = "\n\n---\n\n".join(all_thinking) if all_thinking else ""

    print(f"\n✨ Aggregator complete — {len(all_citations)} source(s) cited")

    return {
        **state,
        "final_answer":  final_answer,
        "final_thinking": final_thinking,
        "citations":     all_citations,
    }


# ── Dispatch: fast_check → planner branch ─────────────────────────────────────
def route_after_fast_check(state: GraphState):
    """Route to full planner (multi) or lightweight classifier (single)."""
    return "planner" if state["is_multi"] else "single_domain_planner"


# ── Dispatch: validate_plan → Send to parallel workers ────────────────────────
def dispatch_workers(state: GraphState):
    """
    LangGraph Send API — fans out one Send per validated task.
    All domain_agent nodes run in parallel.
    """
    return [
        Send("domain_agent", {"task": task, "agent_results": []})
        for task in state["tasks"]
    ]


# ── Build and compile the graph ────────────────────────────────────────────────
def build_graph():
    """
    Graph topology:
        START → fast_check
                  ↓ (is_multi=True)  ↓ (is_multi=False)
               planner        single_domain_planner
                  ↓                    ↓
              validate_plan ←──────────┘
                  ↓  Send API (parallel)
             domain_agent  domain_agent  domain_agent ...
                  ↓  (operator.add merges results)
               aggregator
                  ↓
                 END
    """
    graph = StateGraph(GraphState)

    # ── Nodes ──
    graph.add_node("fast_check",            fast_check_node)
    graph.add_node("planner",               planner_node)
    graph.add_node("single_domain_planner", single_domain_planner_node)
    graph.add_node("validate_plan",         validate_plan_node)
    graph.add_node("domain_agent",          domain_agent_node)
    graph.add_node("aggregator",            aggregator_node)

    # ── Edges ──
    graph.add_edge(START, "fast_check")

    # fast_check → planner OR single_domain_planner
    graph.add_conditional_edges(
        "fast_check",
        route_after_fast_check,
        {
            "planner":               "planner",
            "single_domain_planner": "single_domain_planner",
        },
    )

    # Both planners → validate
    graph.add_edge("planner",               "validate_plan")
    graph.add_edge("single_domain_planner", "validate_plan")

    # validate → parallel domain_agent workers via Send
    graph.add_conditional_edges(
        "validate_plan",
        dispatch_workers,
        ["domain_agent"],
    )

    # all workers → aggregator (LangGraph waits for all Send nodes)
    graph.add_edge("domain_agent", "aggregator")
    graph.add_edge("aggregator",   END)

    return graph.compile()


# ── Expose compiled graph ──────────────────────────────────────────────────────
rag_graph = build_graph()


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "What are the symptoms of diabetes?",
        "What are the tax deduction rules and what is the penalty clause in a contract?",
        "Explain the medical risk of surgery, the legal liability, and the tax implications of medical expenses.",
    ]

    for query in test_queries:
        print("\n" + "=" * 70)
        print(f"Query: {query}")
        print("=" * 70)

        result = rag_graph.invoke({
            "original_query": query,
            "is_multi":       False,
            "tasks":          [],
            "agent_results":  [],
            "final_answer":   "",
            "final_thinking": "",
            "citations":      [],
        })

        print(f"\n📝 Final Answer:\n{result['final_answer']}")
        print(f"\n📚 Citations ({len(result['citations'])}):")
        for c in result["citations"]:
            print(f"  [{c['domain'].upper()}] Page {c['page']} — {c['source']}")