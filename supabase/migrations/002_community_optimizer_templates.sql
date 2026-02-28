-- Community Optimization Templates (run in Supabase SQL Editor if you need this table)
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
