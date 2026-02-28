-- BananaAlgo Community Presets
-- Run this in the Supabase SQL Editor to create the table.
--
-- Setup:
-- 1. Create a project at https://supabase.com (free tier works)
-- 2. SQL Editor -> New query -> paste and run this script
-- 3. Project Settings -> API: copy Project URL and anon key
-- 4. Set env vars: SUPABASE_URL, SUPABASE_ANON_KEY
-- See docs/COMMUNITY_SETUP.md for details.

create table if not exists community_presets (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  description text,
  author_name text,
  params jsonb not null,
  tags text[] default '{}',
  created_at timestamptz default now()
);

-- Optional: Add index for faster ordering
create index if not exists idx_community_presets_created_at
  on community_presets (created_at desc);

create index if not exists idx_community_presets_tags
  on community_presets using gin (tags);

-- Row Level Security: allow public read and insert (no auth required)
alter table community_presets enable row level security;

-- Create policies (only if they don't exist to avoid errors)
do $$
begin
  if not exists (
    select 1 from pg_policies 
    where tablename = 'community_presets' 
    and policyname = 'Allow public read'
  ) then
    create policy "Allow public read" on community_presets
      for select using (true);
  end if;
end $$;

do $$
begin
  if not exists (
    select 1 from pg_policies 
    where tablename = 'community_presets' 
    and policyname = 'Allow public insert'
  ) then
    create policy "Allow public insert" on community_presets
      for insert with check (true);
  end if;
end $$;

-- Community Optimization Templates (method, validation, objective, param ranges)
create table if not exists community_optimizer_templates (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  description text,
  author_name text,
  config jsonb not null,
  tags text[] default '{}',
  created_at timestamptz default now()
);

create index if not exists idx_community_optimizer_templates_created_at
  on community_optimizer_templates (created_at desc);

create index if not exists idx_community_optimizer_templates_tags
  on community_optimizer_templates using gin (tags);

alter table community_optimizer_templates enable row level security;

do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'community_optimizer_templates' and policyname = 'Allow public read') then
    create policy "Allow public read" on community_optimizer_templates for select using (true);
  end if;
end $$;

do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'community_optimizer_templates' and policyname = 'Allow public insert') then
    create policy "Allow public insert" on community_optimizer_templates for insert with check (true);
  end if;
end $$;
