"""The 10-task evaluation suite.

Every task is self-contained: answerable from model knowledge or from source
material embedded in the prompt (no web or tool access needed), so both
systems compete purely on architecture. Each task carries a rubric the judge
scores against.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    title: str
    prompt: str
    rubric: list[str]


_PRESS_RELEASE_SOURCE = """\
Northfield Robotics today announced the closing of a $48M Series B round led
by Halvorsen Capital, with participation from existing investors Grid Line
Ventures and Tanaka Growth Fund. The company builds autonomous mobile robots
for mid-size warehouse operators, a segment it says is underserved by
enterprise-focused incumbents. Northfield reported 214% year-over-year revenue
growth and 41 production deployments across North America and Europe. The new
capital will fund expansion of its manufacturing line in Grand Rapids,
doubling of the applied-ML team, and entry into the Japanese market in
partnership with Tanaka. CEO Priya Raman said the round was oversubscribed and
that the company chose investors "for distribution reach, not just capital."
Northfield was founded in 2019, employs 143 people, and has raised $71M to
date. The company declined to disclose its valuation. Analysts note the
warehouse-automation sector saw 38 funding rounds last year, but consolidation
is expected as hardware margins tighten and customers favor vendors with
proven service networks."""

_METRICS_SOURCE = """\
Weekly activation funnel, SaaS product "Ledgerly", last 6 weeks:

week | signups | activated (<24h) | activated (<7d) | churned (<30d) | support tickets
 W1  |  1,840  |      412         |      886        |      231       |      164
 W2  |  1,795  |      401         |      871        |      240       |      158
 W3  |  2,610  |      488         |    1,102        |      384       |      301
 W4  |  2,585  |      466         |    1,058        |      419       |      377
 W5  |  2,540  |      451         |    1,021        |      466       |      388
 W6  |  2,470  |      440         |      992        |      471       |      405

Context: a paid acquisition campaign started in W3 and is still running.
Onboarding flow and pricing were unchanged over the period. Support team size
was constant at 6 agents."""

_REWRITE_SOURCE = """\
Due to the fact that our team has made the decision to implement a
transitioning of the legacy reporting system in the direction of the new
analytics platform, all personnel who are currently in possession of dashboards
which were created utilizing the old system are hereby requested to engage in
the process of migrating said dashboards prior to the date of March 15th, at
which point in time the legacy system will undergo decommissioning and will
subsequently no longer be in a state of being accessible. In the event that
assistance is required, the data team can be contacted. It should be noted that
dashboards which have not undergone migration by the aforementioned deadline
will experience permanent deletion, with no possibility of recovery being
available at any future point in time."""


TASKS: list[Task] = [
    Task(
        id="t01_tls_explainer",
        category="technical_explainer",
        title="Explain the TLS handshake",
        prompt=(
            "Write an explainer for junior developers on how HTTPS actually "
            "protects traffic: what happens during a TLS 1.3 handshake, what "
            "problems certificates and certificate authorities solve, and what "
            "can still go wrong (expired certs, MITM on a bad CA, downgrade "
            "attacks). Use a concrete browser-to-server example throughout. "
            "Target ~800 words."
        ),
        rubric=[
            "Technical accuracy of the TLS 1.3 handshake description (key exchange, no RSA key transport, 1-RTT)",
            "Explains the role of certificates and CAs correctly",
            "Covers realistic failure modes, not just the happy path",
            "Uses one concrete running example rather than abstract description",
            "Accessible to a junior developer without dumbing down",
        ],
    ),
    Task(
        id="t02_db_comparison",
        category="comparative_analysis",
        title="PostgreSQL vs MongoDB recommendation",
        prompt=(
            "A 6-person startup is building a B2B invoicing SaaS (structured "
            "financial records, strong consistency needs, expected 10k "
            "customers in 3 years). Compare PostgreSQL and MongoDB for their "
            "primary datastore and make a clear recommendation. Cover data "
            "model fit, transactions/consistency, scaling path, operational "
            "burden for a small team, and ecosystem. End with a decision and "
            "the conditions under which you would reverse it."
        ),
        rubric=[
            "Comparison is grounded in the stated business context, not generic",
            "Technically accurate about both databases' current capabilities",
            "Covers all five requested dimensions",
            "Makes an unambiguous recommendation with reversal conditions",
            "Balanced — steelmans the non-recommended option",
        ],
    ),
    Task(
        id="t03_url_shortener_design",
        category="design_doc",
        title="URL shortener design doc",
        prompt=(
            "Write an engineering design doc for a URL shortener service "
            "expected to handle 100M new links/year and 10B redirects/year. "
            "Include: goals and non-goals, API design, data model, short-code "
            "generation approach (with collision handling), redirect-path "
            "architecture and caching, analytics capture, and the top 3 "
            "failure modes with mitigations. Use concrete numbers for "
            "capacity estimates."
        ),
        rubric=[
            "Capacity estimates are worked out with plausible arithmetic",
            "Short-code generation handles collisions and is sized to the scale given",
            "Redirect path is designed for the read-heavy ratio (caching, latency)",
            "Includes goals/non-goals and all requested sections",
            "Failure modes are specific and mitigations actionable",
        ],
    ),
    Task(
        id="t04_press_release_brief",
        category="summarization",
        title="Executive brief from a press release",
        prompt=(
            "Summarize the following press release into a brief for a VC "
            "partner deciding in 60 seconds whether to read further. Format: "
            "3-sentence summary, then 5 key facts as bullets, then 2 "
            "questions a diligent investor should ask next. Do not invent "
            "facts not present in the source.\n\n---\n" + _PRESS_RELEASE_SOURCE
        ),
        rubric=[
            "Faithful to the source — no invented or distorted facts",
            "Picks the genuinely decision-relevant facts (growth, deployments, total raised, undisclosed valuation)",
            "Follows the requested three-part format exactly",
            "Investor questions are sharp and non-obvious",
            "Concise enough to actually read in ~60 seconds",
        ],
    ),
    Task(
        id="t05_ml_study_plan",
        category="planning",
        title="12-week ML study plan",
        prompt=(
            "Design a 12-week study plan for a working software engineer (10 "
            "hrs/week) going from no ML background to building and deploying "
            "a small end-to-end ML project. For each week give: topic, why it "
            "comes at this point, concrete resources or exercises, and a "
            "checkable milestone. Include two checkpoint weeks for catch-up "
            "and a realistic final project."
        ),
        rubric=[
            "Progression is pedagogically sound (prerequisites before dependents)",
            "Fits the stated 10 hrs/week budget realistically",
            "Every week has a concrete, checkable milestone",
            "Includes the two catch-up checkpoints and a scoped final project",
            "Resources/exercises are specific, not 'read about neural networks'",
        ],
    ),
    Task(
        id="t06_monorepo_memo",
        category="persuasive_memo",
        title="Monorepo adoption memo",
        prompt=(
            "Write a memo to engineering leadership at a 120-engineer company "
            "(currently ~40 polyglot repos, growing 30% yearly) recommending "
            "for or against consolidating into a monorepo. Take a clear "
            "position. Address: build tooling, CI cost, code sharing, "
            "ownership boundaries, and migration risk. Acknowledge the "
            "strongest counterargument and rebut it. One page."
        ),
        rubric=[
            "Takes and sustains a clear position",
            "Addresses all five requested dimensions with substance",
            "Steelmans and rebuts the strongest counterargument",
            "Calibrated to the stated company size and polyglot reality",
            "Reads like a crisp one-page memo, not an essay",
        ],
    ),
    Task(
        id="t07_git_tutorial",
        category="tutorial",
        title="Git branching tutorial",
        prompt=(
            "Write a hands-on tutorial teaching Git branching to a developer "
            "who commits to main but has never branched. Cover: creating and "
            "switching branches, merging, resolving a merge conflict "
            "(walk through a real conflict with file contents shown), and "
            "when to rebase vs merge. Every concept must come with exact "
            "commands and expected output the reader can follow along with."
        ),
        rubric=[
            "Commands are correct and runnable in sequence",
            "The merge-conflict walkthrough shows actual file contents and conflict markers",
            "Rebase vs merge guidance is accurate and practical",
            "Sequencing works as a follow-along (each step builds on the last)",
            "Pitched right for the stated experience level",
        ],
    ),
    Task(
        id="t08_metrics_analysis",
        category="data_analysis",
        title="Activation funnel analysis",
        prompt=(
            "Analyze the following product metrics and write a findings memo "
            "for the head of product: what changed, what is most concerning, "
            "plausible causes, and the 3 highest-priority actions with "
            "expected impact. Compute the rates you rely on (activation %, "
            "churn %, tickets per signup) rather than eyeballing.\n\n---\n"
            + _METRICS_SOURCE
        ),
        rubric=[
            "Arithmetic on rates is correct",
            "Identifies the core pattern: paid traffic grew volume but activation rate fell and churn/tickets rose",
            "Causes are plausible and tied to the stated context (campaign, fixed support team)",
            "Actions are prioritized and specific with expected impact",
            "Distinguishes what the data shows from speculation",
        ],
    ),
    Task(
        id="t09_api_docs",
        category="documentation",
        title="Webhooks API documentation",
        prompt=(
            "Write developer documentation for a fictional payments API's "
            "webhook system ('Paylane'). Must include: how to register an "
            "endpoint, the event envelope schema (JSON example), signature "
            "verification with an HMAC example in Python, retry/backoff "
            "semantics, idempotent handling guidance, and a troubleshooting "
            "FAQ with 4 entries. Keep it internally consistent (same field "
            "names everywhere)."
        ),
        rubric=[
            "All six requested sections present and complete",
            "JSON schema and code examples are syntactically valid",
            "HMAC verification example is cryptographically sensible (timing-safe compare, raw body)",
            "Field names and details are internally consistent across sections",
            "Retry and idempotency guidance reflects real-world webhook practice",
        ],
    ),
    Task(
        id="t10_memo_rewrite",
        category="editing",
        title="Rewrite a bureaucratic memo",
        prompt=(
            "Rewrite the following announcement so a busy engineer "
            "understands it in 15 seconds: plain language, front-loaded "
            "action, under 120 words, no information lost. Then list the 4 "
            "worst writing problems in the original with a one-line "
            "explanation of each.\n\n---\n" + _REWRITE_SOURCE
        ),
        rubric=[
            "Rewrite preserves every fact (deadline, deletion, no recovery, contact)",
            "Rewrite is under 120 words with the action up front",
            "Plain language throughout — no residual bureaucratese",
            "The 4 identified problems are real and well-explained",
            "Overall does the job better than the original for the stated reader",
        ],
    ),
]


def get_task(task_id: str) -> Task:
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"unknown task id: {task_id}")
