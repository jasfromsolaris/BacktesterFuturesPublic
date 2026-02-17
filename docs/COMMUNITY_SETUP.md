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

- **Browse**: Community tab lists shared presets (newest first).
- **Import**: Click "Import" to save a community preset to your local Saved Settings.
- **Share**: Pick a saved preset and click "Share to Community" (add optional description and author name).

## Security

- The `anon` key is designed to be public (used with Row Level Security).
- RLS policies allow anyone to read and insert; no update/delete by default.
- For production, consider requiring auth or adding moderation.
