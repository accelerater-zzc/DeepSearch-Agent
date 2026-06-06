"""Planner Agent — orchestrates Search/Critic/Writer via agents_as_tools."""
from __future__ import annotations

import json
import time

from agents import Agent, Runner, function_tool

from config.settings import settings
from observability.metrics import agent_calls_total, request_duration_seconds
from deepsearch_agents.search_agent import search_agent
from deepsearch_agents.critic_agent import red_critic, blue_critic
from deepsearch_agents.writer_agent import writer_agent


# Wrap each worker agent as a tool callable by the Planner
@function_tool
async def run_search(query: str) -> str:
    """Delegate literature search to SearchAgent. Returns paper summaries JSON."""
    agent_calls_total.labels(agent_name="SearchAgent").inc()
    result = await Runner.run(search_agent, input=query)
    return result.final_output


@function_tool
async def run_red_critic(synthesis: str) -> str:
    """Delegate adversarial critique to RedCritic. Returns challenges and confidence scores."""
    agent_calls_total.labels(agent_name="RedCritic").inc()
    result = await Runner.run(red_critic, input=synthesis)
    return result.final_output


@function_tool
async def run_blue_critic(synthesis: str) -> str:
    """Delegate supportive critique to BlueCritic. Returns supports and confidence scores."""
    agent_calls_total.labels(agent_name="BlueCritic").inc()
    result = await Runner.run(blue_critic, input=synthesis)
    return result.final_output


@function_tool
async def run_writer(query: str, search_results: str, red_output: str, blue_output: str) -> str:
    """Delegate report writing to WriterAgent. Returns the final research synthesis."""
    agent_calls_total.labels(agent_name="WriterAgent").inc()
    writer_input = json.dumps(
        {
            "query": query,
            "search_results": search_results,
            "red_critic": red_output,
            "blue_critic": blue_output,
        },
        ensure_ascii=False,
    )
    result = await Runner.run(writer_agent, input=writer_input)
    return result.final_output


planner_agent = Agent(
    name="PlannerAgent",
    model=settings.planner_model,
    instructions=(
        "You are the Planner for DeepSearch-Agent — a multi-agent scientific research system.\n\n"
        "Given a research query, execute this DAG in order:\n"
        "1. Call run_search(query) — retrieve and index relevant papers\n"
        "2. Call run_red_critic(search_results) — adversarial challenge of findings\n"
        "3. Call run_blue_critic(search_results) — supportive verification of findings\n"
        "4. Call run_writer(query, search_results, red_output, blue_output) — synthesize final report\n\n"
        "Steps 2 and 3 can be issued concurrently. Always complete all 4 steps.\n"
        "Return the WriterAgent output as your final answer."
    ),
    tools=[run_search, run_red_critic, run_blue_critic, run_writer],
)


async def run_research(query: str) -> str:
    """Entry point — run the full research pipeline and return the final report."""
    agent_calls_total.labels(agent_name="PlannerAgent").inc()
    t0 = time.perf_counter()
    result = await Runner.run(planner_agent, input=query)
    request_duration_seconds.observe(time.perf_counter() - t0)
    return result.final_output
