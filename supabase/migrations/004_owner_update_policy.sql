-- Allow owners to update their own community presets (e.g. rename).
-- Required for PATCH with user JWT (anon key + Bearer token) to work.

do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'community_presets' and policyname = 'Allow owner update') then
    create policy "Allow owner update" on community_presets
      for update using (auth.uid() = owner_id);
  end if;
end $$;
