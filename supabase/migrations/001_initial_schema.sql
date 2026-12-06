create extension if not exists pgcrypto;

create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = timezone('utc', now());
    return new;
end;
$$;

create table public.research_projects (
    id uuid primary key default gen_random_uuid(),
    title text not null,
    subject text not null,
    assignment text not null,
    status text not null default 'draft'
        check (status in ('draft', 'running', 'completed', 'failed', 'archived')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.conversations (
    id uuid primary key default gen_random_uuid(),
    title text not null,
    active_subject text,
    memory_summary text not null default '',
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.conversation_messages (
    id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references public.conversations(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default timezone('utc', now())
);

create table public.research_specs (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    version integer not null check (version > 0),
    subject_category text not null,
    entity_identity text not null,
    objectives jsonb not null default '[]'::jsonb,
    research_domains jsonb not null default '[]'::jsonb,
    geography text,
    timeframe text,
    audience text,
    expected_depth text not null default 'standard'
        check (expected_depth in ('standard', 'comprehensive')),
    required_evidence_types jsonb not null default '[]'::jsonb,
    potential_sensitivities jsonb not null default '[]'::jsonb,
    assumptions jsonb not null default '[]'::jsonb,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, version)
);

create table public.clarification_questions (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    question text not null,
    answer text,
    status text not null default 'open'
        check (status in ('open', 'answered', 'dismissed')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.research_plans (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    version integer not null check (version > 0),
    research_questions jsonb not null default '[]'::jsonb,
    primary_source_priorities jsonb not null default '[]'::jsonb,
    stopping_conditions jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, version)
);

create table public.research_tasks (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    plan_id uuid references public.research_plans(id) on delete set null,
    question text not null,
    domain text,
    source_categories jsonb not null default '[]'::jsonb,
    status text not null default 'pending'
        check (status in ('pending', 'running', 'completed', 'failed', 'skipped')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.sources (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    title text not null,
    publisher text,
    author text,
    original_url text not null,
    canonical_url text not null,
    publication_date date,
    retrieved_at timestamptz not null default timezone('utc', now()),
    source_category text not null default 'unknown'
        check (source_category in ('primary', 'secondary', 'tertiary', 'unknown')),
    source_type text,
    content_hash text,
    metadata jsonb not null default '{}'::jsonb,
    retrieval_status text not null default 'pending'
        check (retrieval_status in ('pending', 'retrieved', 'blocked', 'failed')),
    retrieval_error text,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, canonical_url)
);

create unique index sources_project_content_hash_idx
    on public.sources (project_id, content_hash)
    where content_hash is not null;

create table public.source_passages (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    source_id uuid not null references public.sources(id) on delete cascade,
    passage_text text not null,
    page_number integer check (page_number is null or page_number > 0),
    section_heading text,
    paragraph_reference text,
    extraction_method text not null default 'html',
    content_hash text not null,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (source_id, content_hash)
);

create table public.claims (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    statement text not null,
    claim_type text not null
        check (claim_type in ('fact', 'official_statement', 'allegation', 'opinion', 'analysis', 'disputed')),
    research_topic text,
    geography text,
    applicable_timeframe text,
    verification_status text not null default 'unverified'
        check (verification_status in ('supported', 'partially_supported', 'unsupported', 'conflicted', 'unverified')),
    evidence_strength text
        check (evidence_strength is null or evidence_strength in ('strong', 'moderate', 'weak', 'none')),
    attribution text,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.evidence_links (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    claim_id uuid not null references public.claims(id) on delete cascade,
    passage_id uuid not null references public.source_passages(id) on delete cascade,
    relationship text not null
        check (relationship in ('supports', 'contradicts', 'contextualizes')),
    assessment_note text,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (claim_id, passage_id, relationship)
);

create table public.verification_results (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    claim_id uuid not null references public.claims(id) on delete cascade,
    verifier text not null,
    status text not null
        check (status in ('supported', 'partially_supported', 'unsupported', 'conflicted', 'unverified')),
    note text not null,
    source_appropriateness text,
    independent_corroboration boolean not null default false,
    verified_at timestamptz not null default timezone('utc', now()),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.contradictions (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    claim_id uuid not null references public.claims(id) on delete cascade,
    description text not null,
    resolution_status text not null default 'unresolved'
        check (resolution_status in ('unresolved', 'partially_resolved', 'resolved')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.contradiction_evidence (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    contradiction_id uuid not null references public.contradictions(id) on delete cascade,
    passage_id uuid not null references public.source_passages(id) on delete cascade,
    perspective text not null,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (contradiction_id, passage_id)
);

create table public.document_outlines (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    version integer not null check (version > 0),
    outline jsonb not null,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, version)
);

create table public.backgrounders (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    version integer not null check (version > 0),
    title text not null,
    research_cutoff date not null,
    executive_summary text,
    limitations jsonb not null default '[]'::jsonb,
    docx_storage_path text,
    pdf_storage_path text,
    status text not null default 'draft'
        check (status in ('draft', 'generated', 'reviewed', 'published')),
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, version)
);

create table public.backgrounder_sections (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    backgrounder_id uuid not null references public.backgrounders(id) on delete cascade,
    parent_section_id uuid references public.backgrounder_sections(id) on delete set null,
    position integer not null check (position >= 0),
    heading text not null,
    purpose text,
    content text not null,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (backgrounder_id, position)
);

create table public.section_claims (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    section_id uuid not null references public.backgrounder_sections(id) on delete cascade,
    claim_id uuid not null references public.claims(id) on delete cascade,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (section_id, claim_id)
);

create table public.citation_links (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    section_id uuid not null references public.backgrounder_sections(id) on delete cascade,
    claim_id uuid not null references public.claims(id) on delete cascade,
    source_id uuid not null references public.sources(id) on delete cascade,
    passage_id uuid references public.source_passages(id) on delete set null,
    citation_label text,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (section_id, claim_id, source_id, passage_id)
);

create table public.research_execution_logs (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    stage text not null,
    status text not null check (status in ('started', 'completed', 'failed', 'skipped')),
    provider text,
    message text,
    duration_ms integer check (duration_ms is null or duration_ms >= 0),
    token_usage jsonb not null default '{}'::jsonb,
    estimated_cost numeric(12, 6),
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now())
);

create table public.reference_documents (
    id uuid primary key default gen_random_uuid(),
    project_id uuid not null references public.research_projects(id) on delete cascade,
    storage_path text not null,
    original_filename text not null,
    media_type text,
    file_size_bytes bigint check (file_size_bytes is null or file_size_bytes >= 0),
    extraction_metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default timezone('utc', now()),
    updated_at timestamptz not null default timezone('utc', now()),
    unique (project_id, storage_path)
);

create index research_projects_updated_idx
    on public.research_projects (updated_at desc);
create index conversations_updated_idx
    on public.conversations (updated_at desc);
create index conversation_messages_history_idx
    on public.conversation_messages (conversation_id, created_at, id);
create index research_tasks_project_status_idx
    on public.research_tasks (project_id, status);
create index sources_project_published_idx
    on public.sources (project_id, publication_date desc);
create index source_passages_source_page_idx
    on public.source_passages (source_id, page_number);
create index claims_project_status_idx
    on public.claims (project_id, verification_status);
create index evidence_links_claim_idx
    on public.evidence_links (claim_id);
create index evidence_links_passage_idx
    on public.evidence_links (passage_id);
create index verification_results_claim_verified_idx
    on public.verification_results (claim_id, verified_at desc);
create index research_execution_logs_project_created_idx
    on public.research_execution_logs (project_id, created_at);

do $$
declare
    table_name text;
    project_tables text[] := array[
        'research_specs', 'clarification_questions', 'research_plans', 'research_tasks',
        'sources', 'source_passages', 'claims', 'evidence_links', 'verification_results',
        'contradictions', 'contradiction_evidence', 'document_outlines', 'backgrounders',
        'backgrounder_sections', 'section_claims', 'citation_links',
        'research_execution_logs', 'reference_documents'
    ];
begin
    execute 'alter table public.research_projects enable row level security';
    execute 'alter table public.conversations enable row level security';
    execute 'alter table public.conversation_messages enable row level security';

    foreach table_name in array project_tables loop
        execute format('alter table public.%I enable row level security', table_name);
    end loop;
end;
$$;

do $$
declare
    table_name text;
    timestamp_tables text[] := array[
        'research_projects', 'conversations', 'research_specs', 'clarification_questions',
        'research_plans', 'research_tasks', 'sources', 'source_passages', 'claims',
        'evidence_links', 'verification_results', 'contradictions', 'contradiction_evidence',
        'document_outlines', 'backgrounders', 'backgrounder_sections', 'section_claims',
        'citation_links', 'research_execution_logs', 'reference_documents'
    ];
begin
    foreach table_name in array timestamp_tables loop
        execute format(
            'create trigger set_updated_at before update on public.%I '
            'for each row execute function public.set_updated_at()',
            table_name
        );
    end loop;
end;
$$;

insert into storage.buckets (id, name, public)
values
    ('reference-documents', 'reference-documents', false),
    ('backgrounder-docx', 'backgrounder-docx', false),
    ('backgrounder-pdf', 'backgrounder-pdf', false),
    ('project-assets', 'project-assets', false)
on conflict (id) do nothing;
