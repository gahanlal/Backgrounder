# Backgrounder

Backgrounder is an AI-assisted research workspace for creating source-linked backgrounders,
fact sheets, timelines, and media-kit briefs.

Describe your subject and assignment in the chat to start researching. You can create separate
chats, ask follow-up questions, review the supporting sources, and download completed drafts as
Word files.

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

1. Describe the subject and research you need in the chat.
2. Optionally use **Research settings** to set the subject, backgrounder type, geography,
   research period, or audience explicitly.
3. Answer any clarification questions in the same chat.
4. Open **Research review** to inspect sources, claims, and outstanding questions, or download
   a completed draft as a Word document.

Choose an editorial backgrounder for detailed reporting context, a media-kit backgrounder for
a concise press-kit overview, a fact sheet for quick reference, or a timeline for chronological
events. When no subject is set explicitly, the configured model identifies it from the message;
if none is identified, the app asks for one. The app may also ask other questions if the
assignment is unclear. Review the identified subject in **Research settings** and correct it
when necessary.

The workflow searches each planned question in order, records its query and result count, and
continues after an empty result. It checks coverage against numbered, supported, source-linked
body paragraphs. It performs up to two targeted coverage-repair passes by default.
If assignment questions remain partial or unanswered, it saves an incomplete research packet
instead of offering a completed backgrounder or Word download. Defaults allow up to 20 initial
queries and 20 eligible sources, with bounded replacement attempts and follow-up searches.
Sequential searches and the larger budgets can take longer and use more provider requests.

### Source selection

The default priority list includes Reuters, AP, BBC, Financial Times, The Wall Street Journal,
The Hindu, The Indian Express, Business Standard, Mint, Nature, the UN, WHO, World Bank, IMF
and OECD. Selected government and academic domain suffixes and possible subject-owned official
sites are also prioritized. Other publishers must be explicitly approved through the
`TRUSTED_SOURCE_DOMAINS` setting, a JSON list of hostnames, for example
`["publisher.example"]`. Common blog and user-publishing platforms are excluded even if listed.
Domain matches use hostname boundaries.

Each retrieved page is also screened for relevance, identifiable authority and the kind of
evidence it provides; rejected or unassessed pages cannot supply claims. A relevant official
statement is an attributed account, not independent confirmation. A domain or model assessment
does not guarantee accuracy, independence or trustworthy content. The workflow does not use a
source-count vote to establish truth; material disputes and missing perspectives still need
editorial investigation. Exclusions and their reasons appear in **Editorial QA**. Older saved
runs can contain unassessed sources and must be reviewed manually.

The policy draws on the [SPJ Code of Ethics](https://spjethics.org/code/), the Online News
Association's [source reliability guidance](https://ethics.journalists.org/topics/sources-reliability-and-attribution/),
and published standards from [Reuters](https://reutersagency.com/about/standards-values/),
[AP](https://www.ap.org/about/news-values-and-principles/news-values-introduction/),
[BBC](https://downloads.bbc.co.uk/guidelines/editorialguidelines/pdfs/Section_03_Accuracy.pdf),
[FT](https://aboutus.ft.com/company/our-standards),
[The Wall Street Journal](https://newsliteracy.wsj.com/standards-and-ethics/),
[The Hindu](https://www.thehindu.com/news/national/living-our-values-code-of-editorial-values/article59990156.ece),
[The Indian Express](https://indianexpress.com/article/india/code-of-ethics-for-digital-news-websites-6758543/),
[Business Standard](https://www.business-standard.com/code-of-conduct),
[Mint](https://www.livemint.com/mint-code) and
[Nature](https://www.nature.com/nature/editorial-policies/peer-review). These are selection
signals, not article endorsements. Indian academic and research suffixes follow the
[ERNET registry](https://www.registry.ernet.in/).

## Agent workflow architecture

The app uses GPT-4o-mini for the research and editorial roles, coordinated by a LangGraph
workflow. These are roles in a workflow, not separate people or independent fact-checkers.

```mermaid
flowchart TD
    User["User: subject, assignment and follow-ups"] --> Chat["Streamlit chat"]
    Store["Chat history and per-chat memory<br/>(Supabase if configured)"] <--> Chat
    Chat --> Identify["Identify subject from message if not set"]
    Identify -->|Needs a subject| User
    Identify --> Clarify["Clarification check using conversation context"]
    Clarify -->|Needs clarification| User
    Clarify -->|Ready to research| Spec["Understand assignment and build research plan"]

    subgraph Research["LangGraph research workflow"]
        Spec --> Search["Search every planned question in sequence<br/>OpenAI web search, then provider fallbacks"]
        Search --> Retrieve["Retrieve and extract source passages<br/>respect robots.txt"]
        Retrieve --> Claims["Screen source authority; extract timed and scoped claims"]
        Claims --> Gaps["Identify gaps and run targeted follow-up searches"]
        Gaps --> Reassess["Reassess remaining gaps"]
        Reassess --> Compare["Screen conflicts and suggest possible corroboration"]
        Compare --> Outline["Plan editorial outline"]
        Outline --> Draft["Select claims and rewrite linked paragraphs"]
        Draft --> Review["Editorial review"]
        Review -->|Revise, within limits| Draft
        Review -->|Pass| Coverage["Assess assignment coverage"]
        Coverage -->|Up to two targeted repair passes| Gaps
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
context but is not evidence. Search and retrieval are bounded, and inaccessible sources can
still prevent coverage. Coverage assessments are cross-checked against claim links, but the
model can still misclassify whether a paragraph answers a question. Corroboration suggestions and
prose checks are model assessments, not proof that reporting is independent or facts are correct.
A human editor must verify the output.

Expected source rejections such as robots `403` responses are recorded in the research review
and omitted from normal logs. The downloadable/chat deliverable contains the narrative and
source register containing only cited sources; model limitations, coverage gaps, conflicts and
editor checks remain in the separate **Editorial QA** panel.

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
