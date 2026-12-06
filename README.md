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

## Important

AI-generated research can be incomplete or incorrect. Always check the original sources,
facts, dates, context, attribution, and missing perspectives before relying on or publishing
the output.

The app is intended for a single trusted user and has no login. Run it locally; it is not
ready for public deployment. Never commit or share credentials, `.env`, or
`.streamlit/secrets.toml`.
