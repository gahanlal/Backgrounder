# Backgrounder

Backgrounder is an AI-assisted research workspace for creating source-linked backgrounders,
fact sheets, timelines, and media-kit briefs.

Enter a subject and an assignment to start researching. You can create separate chats, ask
follow-up questions, review the supporting sources, and download completed drafts as Word files.

## Getting started

1. Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
2. Install the project dependencies:

   ```bash
   uv sync
   ```

3. Configure your credentials:
   - **Streamlit:** Copy [the secrets template](.streamlit/secrets.toml.example) to
     `.streamlit/secrets.toml`, or add the entries in Streamlit's app secrets settings.
   - **Local alternative:** Copy `.env.example` to `.env`.

   Add your OpenAI API key and any optional service credentials you want to use.
   Streamlit secrets take precedence over `.env`. Restart the app after changing credentials.

4. Start the app:

   ```bash
   uv run streamlit run app.py
   ```

Chat history is temporary unless a Supabase database is configured. For persistent chats,
configure the database credentials and apply the migration in `supabase/migrations`.
Streamlit deployments can install dependencies from `requirements.txt`.

## Using Backgrounder

1. Enter a subject and choose a backgrounder type.
2. Describe the research you need in the chat.
3. Review the draft, sources, claims, and outstanding questions.
4. Download the completed draft as a Word document.

Choose an editorial backgrounder for detailed reporting context, a media-kit backgrounder for
a concise press-kit overview, a fact sheet for quick reference, or a timeline for chronological
events. If the assignment is unclear, the app may ask a question before starting research.

If a draft cannot be completed, the app may save an incomplete research packet instead.
This packet is not an approved backgrounder.

## Agent workflow architecture

The app uses GPT-4o-mini for the research and editorial roles, coordinated by a LangGraph
workflow. These are roles in a workflow, not separate people or independent fact-checkers.

```mermaid
flowchart TD
    User["User: subject, assignment and follow-ups"] --> Chat["Streamlit chat"]
    Store["Chat history and per-chat memory<br/>(Supabase if configured)"] <--> Chat
    Chat --> Clarify["Clarification check using conversation context"]
    Clarify -->|Needs clarification| User
    Clarify -->|Ready to research| Spec["Understand assignment and build research plan"]

    subgraph Research["LangGraph research workflow"]
        Spec --> Search["Search by research question<br/>OpenAI web search, then provider fallbacks"]
        Search --> Retrieve["Retrieve and extract source passages<br/>respect robots.txt"]
        Retrieve --> Claims["Extract claims and assess support against passages"]
        Claims --> Gaps["Identify gaps and run targeted follow-up searches"]
        Gaps --> Reassess["Reassess remaining gaps"]
        Reassess --> Compare["Screen conflicts and suggest possible corroboration"]
        Compare --> Outline["Plan editorial outline"]
        Outline --> Draft["Select claims and rewrite linked paragraphs"]
        Draft --> Review["Editorial review"]
        Review -->|Revise, within limits| Draft
        Review -->|Pass| Coverage["Assess assignment coverage"]
        Coverage -->|Research missing answers, within limits| Gaps
    end

    Coverage -->|Finished| Result["Source-linked draft, limitations and editor checks"]
    Review -->|Unresolved issues| Incomplete["Incomplete research packet"]
    Compare -.->|Review hand-off failure| Incomplete
    Outline -.->|Invalid evidence links| Incomplete
    Draft -.->|Drafting or review hand-off failure| Incomplete
    Retrieve -.->|No usable sources| Error["Explicit research error"]
    Result --> Chat
    Incomplete --> Chat
    Error --> Chat
    Result --> Memory["Update this chat's memory"]
    Memory --> Store
    Result --> Word["Word download"]
```

Retrieved passages and claim links support the draft and review stages; chat memory provides
context but is not evidence. Search and retrieval are bounded, and inaccessible sources or
remaining gaps can limit the result. Corroboration suggestions and prose checks are model
assessments, not proof that reporting is independent or facts are correct. A human editor must
verify the output.

## Evaluating output

[The evaluation cases](evaluation/cases.json) cover Nike marketing and financial context and
Apollo 11.
Their reference facts are linked to primary sources, but the cases are **provisional** and have
not been reviewed or annotated by journalists. They are a starting point, not a publication
quality benchmark.

To compare changes, run each case's subject and assignment before and after the change. Have
an editor inspect the drafts, linked passages, original references, every claim and every
reported conflict. Count factual assertions in the draft, including any unsupported assertions
introduced during rewriting, rather than only the research-stage claims. Generate one blank
review per run; for example, in PowerShell:

```powershell
uv run python -m evaluation.review template apollo-11-mission |
  Set-Content -Encoding utf8 "$env:TEMP\apollo-before.json"
```

Fill in the reviewer role, each check's `covered`, `partial`, or `missing` verdict and an
explanatory note, plus the numbers of claims and conflicts reviewed and found unsupported or
false. Use a separate file for the after run. Then score each completed file:

```powershell
uv run python -m evaluation.review score "$env:TEMP\apollo-before.json"
```

Scores report coverage and error fractions only for what the editor reviewed; zero reviewed
claims or conflicts produce `null` rates, not a perfect score. Review the same scope before and
after. Do not commit private reviews or treat a passing score as proof of factual accuracy.

## Important

AI-generated research can be incomplete or incorrect. Always check the original sources,
facts, dates, context, attribution, and missing perspectives before relying on or publishing
the output.

The app is intended for a single trusted user and has no login. Run it locally; it is not
ready for public deployment. Never commit or share credentials, `.env`, or
`.streamlit/secrets.toml`.
