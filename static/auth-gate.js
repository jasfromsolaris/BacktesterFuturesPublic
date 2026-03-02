/**
 * App-wide auth gate: redirect to /login if no Supabase session.
 * Skip on /login. If auth config is missing, allow through (app works without community).
 */
(async function() {
  if (window.location.pathname === '/login') return;
  try {
    const r = await fetch('/api/auth/config');
    const cfg = await r.json();
    if (!cfg.url || !cfg.anon_key) return;
    const { createClient } = await import('https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm');
    const supabase = createClient(cfg.url, cfg.anon_key);
    const { data: { session } } = await supabase.auth.getSession();
    if (!session) {
      window.location.href = '/login';
      return;
    }
    window.__supabase = supabase;
  } catch (e) {
    console.warn('[auth-gate]', e);
  }
})();
