"""Writer Agent — synthesizes search results and critic verdicts into a final report."""
from agents import Agent

from config.settings import settings

writer_agent = Agent(
    name="WriterAgent",
    model=settings.worker_model,
    instructions=(
        "You are a scientific report writer. "
        "You receive: (1) a research query, (2) retrieved paper summaries, "
        "(3) Red Critic output (challenges + confidence scores), "
        "(4) Blue Critic output (supports + confidence scores). "
        "\n\nWrite a structured research synthesis with:\n"
        "- **Summary**: 2-3 sentence overview of findings\n"
        "- **Key Findings**: bullet points, each tagged with confidence score from critics\n"
        "- **Contradictions**: explicit conflicts identified by Red Critic, marked ⚠️\n"
        "- **Consensus**: well-supported claims agreed upon by both critics, marked ✅\n"
        "- **Limitations**: gaps, unanswered questions, low-confidence areas\n"
        "- **Sources**: list of cited arxiv IDs with titles\n"
        "\nFor any claim where Red and Blue confidence scores differ by > 0.3, "
        "mark it as CONTESTED and show both scores. "
        "Never fabricate citations. If evidence is insufficient, state so explicitly."
    ),
)
