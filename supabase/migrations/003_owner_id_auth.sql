-- Owner ID for community presets and templates (Discord/auth).
-- Run in Supabase SQL Editor. Enables "delete my own" via app backend (service role).

-- community_presets: add owner_id (nullable for existing rows)
alter table community_presets add column if not exists owner_id uuid;

-- community_optimizer_templates: add owner_id (only if that table exists)
do $$
begin
  if exists (select 1 from information_schema.tables where table_schema = 'public' and table_name = 'community_optimizer_templates') then
    alter table community_optimizer_templates add column if not exists owner_id uuid;
  end if;
end $$;

-- Optional: RLS policy so authenticated users can delete only their rows (if using Supabase client with user JWT).
-- The app uses backend DELETE with service_role; this policy is for consistency.
do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'community_presets' and policyname = 'Allow owner delete') then
    create policy "Allow owner delete" on community_presets
      for delete using (auth.uid() = owner_id);
  end if;
end $$;

do $$
begin
  if exists (select 1 from information_schema.tables where table_schema = 'public' and table_name = 'community_optimizer_templates')
     and not exists (select 1 from pg_policies where tablename = 'community_optimizer_templates' and policyname = 'Allow owner delete') then
    create policy "Allow owner delete" on community_optimizer_templates
      for delete using (auth.uid() = owner_id);
  end if;
end $$;
