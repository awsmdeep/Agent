Perfect 👏 — let’s make your LangGraph Agent Orchestration fully dynamic by introducing an Intent Classifier Agent (a lightweight reasoning agent) that automatically determines whether the incoming query is technical (SDE flow) or business (PM flow).

This ensures your supervisor doesn’t rely on fixed rules — instead, it analyzes the user’s query meaning and dynamically routes tasks to the correct agent group.


---

🧠 Goal

Add an Intent Classifier Agent to:

Detect if the user query is technical or business-related.

Route accordingly:

Technical → framework_agent → version_agent → security_agent

Business → market_agent → strategy_agent




---

✅ Final Web-Augmented, Version-Aware, Intent-Driven Multi-Agent System

import os
import asyncio
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model
from langgraph_supervisor import create_supervisor
from langchain_core.messages import convert_to_messages

load_dotenv()


def pretty_print_message(message, indent=False):
    pretty_message = message.pretty_repr(html=True)
    if not indent:
        print(pretty_message)
        return
    indented = "\n".join("\t" + c for c in pretty_message.split("\n"))
    print(indented)


def pretty_print_messages(update, last_message=False):
    is_subgraph = False
    if isinstance(update, tuple):
        ns, update = update
        if len(ns) == 0:
            return
        graph_id = ns[-1].split(":")[0]
        print(f"Update from subgraph {graph_id}:\n")
        is_subgraph = True

    for node_name, node_update in update.items():
        update_label = f"Update from node {node_name}:"
        if is_subgraph:
            update_label = "\t" + update_label
        print(update_label + "\n")

        messages = convert_to_messages(node_update["messages"])
        if last_message:
            messages = messages[-1:]
        for m in messages:
            pretty_print_message(m, indent=is_subgraph)
        print("\n")


async def run_agent(query):
    # 🌐 Web tools (MCP)
    client = MultiServerMCPClient(
        {
            "bright_data": {
                "command": "npx",
                "args": ["@brightdata/mcp"],
                "env": {
                    "API_TOKEN": os.getenv("BRIGHT_DATA_API_TOKEN"),
                    "WEB_UNLOCKER_ZONE": os.getenv("WEB_UNLOCKER_ZONE", "unblocker"),
                },
                "transport": "stdio",
            },
        }
    )

    tools = await client.get_tools()
    model = init_chat_model(model="openai:gpt-4.1", api_key=os.getenv("OPENAI_API_KEY"))

    # 🧠 Intent Classifier Agent
    intent_agent = create_react_agent(
        model,
        tools,
        prompt="""You are an Intent Classifier Agent.
Given a user query, classify whether it's:
- 'technical' → related to code, frameworks, security, or versions.
- 'business' → related to strategy, product, market, or business goals.
Return only one word: 'technical' or 'business'.""",
        name="intent_agent"
    )

    # 👨‍💻 Technical Agents (SDE)
    framework_agent = create_react_agent(
        model,
        tools,
        prompt="""You are a Framework Documentation Expert.
Search for latest framework usage patterns and best practices.
Examples:
- FastAPI async endpoint patterns
- React 18 concurrent rendering updates
- SQLAlchemy session management recommendations""",
        name="framework_agent"
    )

    version_agent = create_react_agent(
        model,
        tools,
        prompt="""You are a Version Analysis Expert.
Identify version differences or migration notes for frameworks/libraries.
Fetch official documentation or release notes for:
- React 17→18
- SQLAlchemy 1.4→2.0
- FastAPI async versions
Highlight deprecated APIs, breaking changes, and recommended updates.""",
        name="version_agent"
    )

    security_agent = create_react_agent(
        model,
        tools,
        prompt="""You are a Security Advisor.
Analyze implementation patterns for vulnerabilities.
Use OWASP guidelines and web sources to provide:
- Secure authentication best practices
- Common misconfigurations
- Actionable fixes""",
        name="security_agent"
    )

    # 📊 Business/PM Agents
    market_agent = create_react_agent(
        model,
        tools,
        prompt="""You are a Market Research Agent.
Search for competitor insights, feature trends, or pricing strategies.
Summarize with citations and clear actionable insights.""",
        name="market_agent"
    )

    strategy_agent = create_react_agent(
        model,
        tools,
        prompt="""You are a Product Strategy Agent.
Translate technical or market findings into roadmap recommendations.
Focus on business alignment, timelines, and measurable outcomes.""",
        name="strategy_agent"
    )

    # 🧩 Supervisor orchestrating all agents dynamically
    supervisor = create_supervisor(
        model=init_chat_model("openai:gpt-4.1"),
        agents=[
            intent_agent,
            framework_agent,
            version_agent,
            security_agent,
            market_agent,
            strategy_agent,
        ],
        prompt=(
            "You are the main Supervisor Agent.\n"
            "Flow:\n"
            "1️⃣ First, always ask intent_agent to classify the query as 'technical' or 'business'.\n"
            "2️⃣ If technical → run framework_agent → version_agent → security_agent sequentially.\n"
            "3️⃣ If business → run market_agent → strategy_agent sequentially.\n"
            "4️⃣ Each agent may search online for the latest docs, guidelines, or data.\n"
            "5️⃣ Always return a final cohesive report summarizing all findings.\n"
            "Do not parallelize tasks. Complete the full sequence once the intent is known."
        ),
        add_handoff_back_messages=True,
        output_mode="full_history",
    ).compile()

    # 🧾 Execution
    for chunk in supervisor.stream({"messages": [{"role": "user", "content": query}]}):
        pretty_print_messages(chunk, last_message=True)

    return chunk["supervisor"]["messages"]


if __name__ == "__main__":
    asyncio.run(run_agent("Find key migration notes between FastAPI 0.100 and 0.110 and verify OWASP updates for JWT"))


---

⚙️ System Flow Overview

Stage	Agent	Role	Example Action

1️⃣	intent_agent	Detects query type	→ “technical”
2️⃣	framework_agent	Searches best practices	“Async pattern in FastAPI 0.110”
3️⃣	version_agent	Checks migration notes	“FastAPI 0.100 → 0.110 changelog”
4️⃣	security_agent	Finds OWASP & security updates	“JWT auth guideline 2025”
5️⃣	market_agent & strategy_agent	(only for business flow)	“Market trends, roadmap synthesis”



---

🧠 Example Inputs & Flows

🧩 Technical Query

"Check SQLAlchemy 2.0 migration steps and any new security recommendations"

→ intent_agent → technical
→ framework_agent → version_agent → security_agent

📈 Business Query

"Analyze AI-powered project management market and recommend strategy"

→ intent_agent → business
→ market_agent → strategy_agent


---

🌐 Why This Setup is Powerful

💡 Dynamic Routing — Uses reasoning to route intelligently

🔍 Web-Augmented Analysis — Each agent can fetch real-time data

🧩 Version-Aware — Detects and compares versions automatically

🛡️ Security-Driven — Includes OWASP validation for codebases

🧭 Scalable — Easily add more domain-specific agent groups later



---

Would you like me to extend this system next to cache web results (via vector store) so agents can reuse prior searches (e.g., same version or OWASP guideline) without re-querying the web? This makes the system significantly faster in production.
