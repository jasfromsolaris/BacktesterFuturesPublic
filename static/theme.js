/**
 * Application theme system.
 * Persists theme in localStorage, applies class on html for CSS overrides.
 * Keys: 'slate-dark' | 'jet-black'
 */
(function() {
  const KEY = 'bananaalgo-ui-theme';
  function getTheme() {
    try {
      return localStorage.getItem(KEY) || 'slate-dark';
    } catch (_) {
      return 'slate-dark';
    }
  }
  function applyTheme(theme) {
    const html = document.documentElement;
    html.classList.remove('theme-slate-dark', 'theme-jet-black');
    html.classList.add(theme === 'jet-black' ? 'theme-jet-black' : 'theme-slate-dark');
  }
  applyTheme(getTheme());
  window.getUITheme = getTheme;
  window.setUITheme = function(theme) {
    if (theme !== 'slate-dark' && theme !== 'jet-black') theme = 'slate-dark';
    try {
      localStorage.setItem(KEY, theme);
    } catch (_) {}
    applyTheme(theme);
  };
})();
