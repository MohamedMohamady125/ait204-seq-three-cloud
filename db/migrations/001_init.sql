-- Three-cloud sequence-model assignment (variant A: Jena Climate
-- temperature forecasting). Tables live in their own `seq` schema
-- because the Supabase free tier caps active projects at two; the
-- schema is exposed through PostgREST alongside `public`.

create schema if not exists seq;

-- The training corpus: hourly temperature readings with their split.
create table if not exists seq.sequences (
    id bigint generated always as identity primary key,
    ts timestamptz not null unique,
    value double precision not null,          -- T (degC)
    split text not null check (split in ('train', 'val', 'test'))
);

-- One row per training run.
create table if not exists seq.runs (
    id uuid primary key default gen_random_uuid(),
    model_type text not null check (model_type in ('lstm', 'attention')),
    hyperparameters jsonb not null default '{}',
    headline_metric double precision not null,  -- test MAE (degC)
    metrics jsonb not null default '{}',        -- mae, rmse, history
    examples jsonb not null default '[]',       -- illustrative inputs for the UI
    created_at timestamptz not null default now()
);

-- Every served prediction, with its attention vector, for the audit trail.
create table if not exists seq.predictions (
    id uuid primary key default gen_random_uuid(),
    input_hash text not null,                   -- SHA-256 of the input window
    predicted_value_or_label jsonb not null,    -- 24 hourly forecasts (degC)
    attention_vector_json jsonb not null,       -- mean attention over queries
    served_by_run_id uuid not null references seq.runs(id) on delete cascade,
    created_at timestamptz not null default now()
);

create index if not exists idx_seq_sequences_ts on seq.sequences (ts);
create index if not exists idx_seq_sequences_split on seq.sequences (split);
create index if not exists idx_seq_predictions_created
    on seq.predictions (created_at desc);

-- PostgREST roles need explicit privileges in a non-default schema.
grant usage on schema seq to anon, authenticated, service_role;
grant select on all tables in schema seq to anon, authenticated;
grant all on all tables in schema seq to service_role;
grant usage, select on all sequences in schema seq to service_role;
alter default privileges in schema seq
    grant select on tables to anon, authenticated;
alter default privileges in schema seq
    grant all on tables to service_role;

-- RLS: anon may only read. Writes go through the API service-role key.
alter table seq.sequences enable row level security;
alter table seq.runs enable row level security;
alter table seq.predictions enable row level security;

create policy anon_read_sequences on seq.sequences
    for select to anon using (true);
create policy anon_read_runs on seq.runs
    for select to anon using (true);
create policy anon_read_predictions on seq.predictions
    for select to anon using (true);
