/**
 * Application theme system.
 * Persists theme in localStorage, applies class on html for CSS overrides.
 * Keys: 'slate-dark' | 'jet-black' | 'custom'
 * For custom: bananaalgo-custom-bg, bananaalgo-custom-panels, bananaalgo-custom-accent.
 * Text (--theme-text, --theme-text-muted) is computed from bg luminance: light bg → dark text, dark bg → light text.
 */
(function() {
  const KEY = 'bananaalgo-ui-theme';
  const KEY_BG = 'bananaalgo-custom-bg';
  const KEY_PANELS = 'bananaalgo-custom-panels';
  const KEY_ACCENT = 'bananaalgo-custom-accent';
  const DEFAULT_BG = '#0f172a';
  const DEFAULT_PANELS = '#1e293b';
  const DEFAULT_ACCENT = '#3b82f6';
  const TEXT_LIGHT_BG = { text: '#0f172a', muted: '#475569' };
  const TEXT_DARK_BG = { text: '#f8fafc', muted: '#94a3b8' };
  const LUMINANCE_THRESHOLD = 0.2;

  function getTheme() {
    try {
      return localStorage.getItem(KEY) || 'slate-dark';
    } catch (_) {
      return 'slate-dark';
    }
  }

  function hexToRgb(hex) {
    const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return m ? { r: parseInt(m[1], 16), g: parseInt(m[2], 16), b: parseInt(m[3], 16) } : null;
  }

  function relativeLuminance(hex) {
    const rgb = hexToRgb(hex);
    if (!rgb) return 0;
    const [r, g, b] = [rgb.r / 255, rgb.g / 255, rgb.b / 255].map(c =>
      c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)
    );
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  function getCustomColors() {
    try {
      return {
        bg: localStorage.getItem(KEY_BG) || DEFAULT_BG,
        panels: localStorage.getItem(KEY_PANELS) || DEFAULT_PANELS,
        accent: localStorage.getItem(KEY_ACCENT) || DEFAULT_ACCENT
      };
    } catch (_) {
      return { bg: DEFAULT_BG, panels: DEFAULT_PANELS, accent: DEFAULT_ACCENT };
    }
  }

  function applyTheme(theme) {
    const html = document.documentElement;
    html.classList.remove('theme-slate-dark', 'theme-jet-black', 'theme-custom');
    ['--theme-bg', '--theme-panels', '--theme-accent', '--theme-text', '--theme-text-muted'].forEach(p => html.style.removeProperty(p));
    if (theme === 'jet-black') {
      html.classList.add('theme-jet-black');
    } else if (theme === 'custom') {
      html.classList.add('theme-custom');
      const c = getCustomColors();
      html.style.setProperty('--theme-bg', c.bg);
      html.style.setProperty('--theme-panels', c.panels);
      html.style.setProperty('--theme-accent', c.accent);
      const lum = relativeLuminance(c.bg);
      const textColors = lum > LUMINANCE_THRESHOLD ? TEXT_LIGHT_BG : TEXT_DARK_BG;
      html.style.setProperty('--theme-text', textColors.text);
      html.style.setProperty('--theme-text-muted', textColors.muted);
    } else {
      html.classList.add('theme-slate-dark');
    }
  }
  applyTheme(getTheme());
  window.getUITheme = getTheme;
  window.getUICustomColors = getCustomColors;
  window.setUITheme = function(theme, customColors) {
    if (theme !== 'slate-dark' && theme !== 'jet-black' && theme !== 'custom') theme = 'slate-dark';
    try {
      localStorage.setItem(KEY, theme);
      if (theme === 'custom' && customColors) {
        if (customColors.bg) localStorage.setItem(KEY_BG, customColors.bg);
        if (customColors.panels) localStorage.setItem(KEY_PANELS, customColors.panels);
        if (customColors.accent) localStorage.setItem(KEY_ACCENT, customColors.accent);
      }
    } catch (_) {}
    applyTheme(theme);
  };
})();
