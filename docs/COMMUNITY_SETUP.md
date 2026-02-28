# Community Settings Sharing (Supabase)

The Community tab lets users share and discover strategy presets. It uses [Supabase](https://supabase.com) as a backend—no server to run.

## Setup (one-time)

1. **Create a Supabase project** at [supabase.com](https://supabase.com) (free tier works).

2. **Run the schema** in the SQL Editor (Supabase Dashboard → SQL Editor):
   - Copy the contents of `supabase/schema.sql`
   - Paste and execute

3. **Get your credentials** from Project Settings → API:
   - Project URL
   - `anon` (public) key

4. **Configure BananaAlgo** by setting environment variables:

   ```bash
   export SUPABASE_URL="https://your-project.supabase.co"
   export SUPABASE_ANON_KEY="your-anon-key"
   ```

   Or add them to `.env` if your setup supports it.

## Usage

- **Browse**: Community tab lists shared presets (newest first). Use **Filter by tag** to show only presets with a given tag.
- **Tags**: When sharing, add tags (comma-separated). You can reuse existing tags or create new ones. Other users can filter by these tags.
- **Import**: Click "Import" to save a community preset to your Saved Settings, or a community optimization template to your Optimizer Templates.
- **Share**: Share a saved **preset** (backtest settings) or an **optimization template** (method, validation, param ranges). Add optional description, author name, and tags.

## Schema updates

**Tags on presets** — If you created `community_presets` before tags existed, run in SQL Editor:

```sql
-- From supabase/migrations/001_add_tags.sql
alter table community_presets add column if not exists tags text[] default '{}';
create index if not exists idx_community_presets_tags on community_presets using gin (tags);
```

**Optimization templates** — To enable sharing of optimizer templates, run the contents of `supabase/migrations/002_community_optimizer_templates.sql` in the SQL Editor (creates `community_optimizer_templates` table with name, description, author_name, config, tags).

## Security

- The `anon` key is designed to be public (used with Row Level Security).
- RLS policies allow anyone to read and insert; no update/delete by default.
- For production, consider requiring auth or adding moderation.
