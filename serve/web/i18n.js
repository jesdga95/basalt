/* Web UI language support.

   Each language is a dictionary file (web/i18n-<code>.js) in the
   BASALT_LOCALES shape. The page's inline script lists them in
   BASALT_LOCALE_FILES: the name shown in the language menu and the file
   to load. Only the language in use is loaded: the one stored in
   localStorage under basalt-lang, else the browser's language when a
   file exists for it, else English. Its dictionary is written with
   document.write during parsing, so it runs before the deferred scripts
   and DOMContentLoaded. BTI18N reads the dictionary when it is asked, so
   it works before the dictionary has arrived.

   BTI18N.setLang(code) switches to a language. A dictionary already
   loaded switches at once; otherwise its file is loaded first and the
   switch happens when it arrives. The last pick wins: an earlier pick
   still loading is dropped. A file that fails to load leaves the
   language as it was and the choice unstored, so the pick can be made
   again. The choice is stored only when the switch happens.

   Switching sets <html lang> and <html dir>, re-applies the data-i18n
   markup and then tells each subscriber. The one "language changed"
   signal is BTI18N.onChange(fn): fn(code) runs after every switch, and
   returns an unsubscribe function. A module that builds markup from its
   own state subscribes once and redraws from that state (and its strings,
   read through t() at draw time, so nothing keeps a translated string
   across a switch). Static markup carries data-i18n instead;
   BTI18N.apply(root) fills a subtree, and runs over the whole page on
   every switch.

   Static labels opt in with data-i18n (text) or data-i18n-title /
   data-i18n-placeholder / data-i18n-aria-label (attributes). Dynamic
   strings go through BTI18N.t(key, params): one whole sentence per key
   with named {placeholders}, plain text only. Markup stays in the
   calling code, which passes the result through esc() before it goes
   into html; values are inserted into the sentence, so other languages
   can reorder words freely. t() returns the key when its dictionary is
   not loaded. */
'use strict';
(function () {
  var files = window.BASALT_LOCALE_FILES || {};
  var tags = { en: 'en-US', ar: 'ar-u-nu-latn', es: 'es-ES', fr: 'fr-FR', hu: 'hu-HU', it: 'it-IT', ko: 'ko-KR', ru: 'ru-RU', tr: 'tr-TR', zh: 'zh-CN' };
  // right-to-left languages: <html dir> follows the language, and the page's stylesheet mirrors its layout under [dir="rtl"]
  var rtl = { ar: true };
  var stored = null;
  try { stored = localStorage.getItem('basalt-lang'); } catch (_) { /* private mode */ }
  var browser = (navigator.language || '').toLowerCase().split('-')[0];
  var lang = files[stored] ? stored : files[browser] ? browser : 'en';
  var listeners = [];
  var pick = 0;   // the latest setLang call; a load that finishes after a newer pick is dropped

  // the dictionary is read at call time: a script that has not run yet leaves it undefined
  function loaded(code) { return !!(window.BASALT_LOCALES && window.BASALT_LOCALES[code]); }
  function dict() { return loaded(lang) ? window.BASALT_LOCALES[lang] : null; }

  if (!loaded(lang)) document.write('<script src="' + files[lang].src + '"><\/script>');

  window.BTI18N = {
    lang: lang,
    tag: tags[lang],
    t: function (key, params) {
      var d = dict();
      var s = (d && d.strings && d.strings[key]) || key;
      if (params) s = s.replace(/\{(\w+)\}/g, function (m, k) { return params[k] != null ? params[k] : m; });
      return s;
    },
    stateLabel: function (state) {
      var d = dict();
      var label = d && d.states && d.states[state];
      if (label) return label;
      var base = state || 'idle';
      return base.charAt(0).toUpperCase() + base.slice(1);
    },
    num: function (v, digits) {
      return new Intl.NumberFormat(this.tag, { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 }).format(v);
    },
    date: function (ts, opts) { return new Date(ts).toLocaleDateString(this.tag, opts); },
    // the language list of the top bar's menu: one entry per language file, named by the file list
    names: Object.keys(files).reduce(function (o, c) { o[c] = files[c].name; return o; }, {}),
    onChange: function (fn) {
      listeners.push(fn);
      return function () { var i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
    },
    apply: function (root) { apply(root || document); },
    setLang: function (code) {
      if (!files[code]) return;
      var token = ++pick;
      if (loaded(code)) { switchTo(code); return; }
      var el = document.createElement('script');
      el.src = files[code].src;
      el.onload = function () { if (token === pick && loaded(code)) switchTo(code); };
      el.onerror = function () { el.parentNode && el.parentNode.removeChild(el); };
      document.head.appendChild(el);
    }
  };

  // the switch itself, once the dictionary is loaded
  function switchTo(code) {
    if (code === lang) return;
    try { localStorage.setItem('basalt-lang', code); } catch (_) { /* private mode: for this page */ }
    lang = code;
    window.BTI18N.lang = code; window.BTI18N.tag = tags[code];
    document.documentElement.lang = code;
    document.documentElement.dir = rtl[code] ? 'rtl' : 'ltr';
    apply(document);
    listeners.slice().forEach(function (fn) {
      try { fn(code); } catch (e) { console.error(e); }
    });
  }

  // text and attributes of one element and of everything under it; the text of an element holding only text (or nothing) is replaced
  function apply(root) {
    var one = function (el, attr) {
      var key = el.getAttribute(attr);
      if (attr === 'data-i18n') {
        if (el.childNodes.length === 0 || (el.childNodes.length === 1 && el.firstChild.nodeType === 3)) el.textContent = window.BTI18N.t(key);
      } else el.setAttribute(attr.slice(10), window.BTI18N.t(key));
    };
    ['data-i18n', 'data-i18n-title', 'data-i18n-placeholder', 'data-i18n-aria-label'].forEach(function (attr) {
      if (root.nodeType === 1 && root.hasAttribute(attr)) one(root, attr);
      root.querySelectorAll('[' + attr + ']').forEach(function (el) { one(el, attr); });
    });
  }

  document.documentElement.lang = lang;
  document.documentElement.dir = rtl[lang] ? 'rtl' : 'ltr';
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', function () { apply(document); });
  else apply(document);
})();
