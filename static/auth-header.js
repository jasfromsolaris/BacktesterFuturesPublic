/**
 * Initialize header user block (avatar, username, sign-out) from Supabase session.
 * Include after auth-gate.js on any page that has #header-right with #discord-account.
 */
(function() {
  async function initHeaderUser() {
    const headerBlock = document.getElementById('discord-account');
    const headerAvatar = document.getElementById('discord-avatar');
    const headerUsername = document.getElementById('discord-username');
    const signOutLink = document.getElementById('sign-out-link');
    if (!headerBlock && !signOutLink) return;

    for (let i = 0; i < 50; i++) {
      if (window.__supabase) break;
      await new Promise(function(r) { setTimeout(r, 100); });
    }
    if (!window.__supabase) return;

    const { data: { session } } = await window.__supabase.auth.getSession();
    if (!session || !session.user) return;

    const user = session.user;
    const meta = user.user_metadata || {};
    const avatarUrl = meta.avatar_url || meta.picture || null;
    const username = meta.full_name || meta.name || meta.user_name || user.email || 'Signed in';

    if (headerBlock) {
      if (headerAvatar) {
        if (avatarUrl) {
          headerAvatar.src = avatarUrl;
          headerAvatar.alt = username;
          headerAvatar.style.display = '';
        } else {
          headerAvatar.style.display = 'none';
        }
      }
      if (headerUsername) headerUsername.textContent = username;
      headerBlock.classList.remove('hidden');
    }

    function onSignOut(e) {
      if (e) e.preventDefault();
      (async function() {
        if (window.__supabase) await window.__supabase.auth.signOut();
        window.location.href = '/login';
      })();
    }

    if (signOutLink) {
      signOutLink.removeEventListener('click', onSignOut);
      signOutLink.addEventListener('click', onSignOut);
    }
  }

  function run() {
    initHeaderUser();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', run);
  } else {
    run();
  }
  // Re-run after a short delay in case auth-gate sets __supabase later
  setTimeout(run, 500);
})();
