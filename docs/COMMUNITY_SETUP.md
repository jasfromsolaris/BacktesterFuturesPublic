# Community Settings Sharing (Supabase)

The Community tab lets users share and discover strategy presets. It uses [Supabase](https://supabase.com) as a backend. **App access requires sign-in with Discord** (Supabase Auth).

## Setup (one-time)

1. **Create a Supabase project** at [supabase.com](https://supabase.com) (free tier works).

2. **Run the schema** in the SQL Editor (Supabase Dashboard → SQL Editor):
   - Copy the contents of `supabase/schema.sql`
   - Paste and execute
   - Then run `supabase/migrations/003_owner_id_auth.sql` to add `owner_id` and allow delete-by-owner.

3. **Enable Discord login** in Supabase:
   - Authentication → Providers → enable **Discord**
   - In [Discord Developer Portal](https://discord.com/developers/applications): create an application, OAuth2 → set **Redirect URL** to your app’s login callback, e.g. `https://your-project.supabase.co/auth/v1/callback` (use your Supabase project URL). Copy **Client ID** and **Client Secret** into Supabase Discord provider.

4. **Redirect URL for your app**: In Supabase Authentication → URL Configuration, add your app’s base URL (e.g. `http://localhost:8000` for dev) under **Redirect URLs** so after Discord login users are sent back to your app (e.g. `http://localhost:8000/login`).

5. **Get credentials** from Supabase: open your project → **Project Settings** (gear) → **API**.
   - **Project URL** (e.g. `https://xxxx.supabase.co`)
   - **anon** (public) key
   - **JWT Secret** — in the same API page, under "JWT Settings" or "Project API keys"; click **Reveal** to copy. Used by the backend to verify Discord login tokens and set/check `owner_id` for share and delete.
   - **service_role** key — keep secret; used for server-side delete only.

6. **Configure BananaAlgo** — put your credentials in a **`.env`** file in the **project root** (same folder as `app.py`):

   - Copy `.env.example` to `.env`, or create a new file named `.env`.
   - Edit `.env` and set (use your real values from step 5):

   ```
   SUPABASE_URL=https://your-project.supabase.co
   SUPABASE_ANON_KEY=your-anon-key
   SUPABASE_JWT_SECRET=your-jwt-secret
   SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
   ```

   The app loads `.env` on startup (via python-dotenv). Restart the app after changing `.env`. Do not commit `.env` — it is in `.gitignore`.

## Usage

- **Sign in**: Opening the app shows a login page; sign in with Discord to access Backtest, Optimize, Community, etc.
- **Browse**: Community tab lists shared presets (newest first). Use **Filter by tag** to show only presets with a given tag.
- **Tags**: When sharing, add tags (comma-separated). You can reuse existing tags or create new ones.
- **Import**: Click "Import" to save a community preset to your Saved Settings, or a community optimization template to your Optimizer Templates.
- **Share**: Share a saved **preset** or **optimization template**. If you’re signed in, the item is linked to your account (**owner_id**).
- **Delete**: Only your own shared presets/templates show a **Delete** button; only the owner can delete them.

**If you don’t see the Delete button** — The button appears only when (1) you’re signed in, (2) the preset/template has an **owner_id** (i.e. it was shared while you were signed in), and (3) the `owner_id` column exists in the database (run `003_owner_id_auth.sql`). Presets shared before sign-in or before that migration have no owner and cannot be deleted from the UI.

## Schema updates

**Tags on presets** — If you created `community_presets` before tags existed, run in SQL Editor:

```sql
alter table community_presets add column if not exists tags text[] default '{}';
create index if not exists idx_community_presets_tags on community_presets using gin (tags);
```

**Optimization templates** — Run the contents of `supabase/migrations/002_community_optimizer_templates.sql` if you need that table.

**Owner ID and delete** — Run `supabase/migrations/003_owner_id_auth.sql` to add `owner_id` to both tables and RLS policies for owner-only delete.

## Security

- The `anon` key is used in the frontend for Supabase Auth (Discord login).
- **SUPABASE_JWT_SECRET** is used by the backend to verify tokens and set/check **owner_id** on share and delete.
- **SUPABASE_SERVICE_ROLE_KEY** is used only for server-side delete (after verifying the requester is the owner). Keep it secret.
