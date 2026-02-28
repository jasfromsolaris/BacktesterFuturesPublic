-- Add tags to community_presets (run if you created the table before tags existed)
alter table community_presets
  add column if not exists tags text[] default '{}';

create index if not exists idx_community_presets_tags
  on community_presets using gin (tags);
