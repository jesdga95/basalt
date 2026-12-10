/* Web UI language support.

   Each locale is a dictionary file (web/i18n-<code>.js) in the
   BASALT_LOCALES shape. Every dictionary is loaded with a classic
   <script> tag before this file; all of them run before the deferred
   app/monitor scripts, so BTI18N is ready when they start. This file
   selects the locale and builds BTI18N from its dictionary.

   The locale is the one stored in localStorage under basalt-lang, else
   the browser's language when a dictionary exists for it, else English.
   The #lang dropdown in the page header (one option per dictionary,
   named by its name field) stores the choice and reloads the page.

   Static labels opt in with data-i18n (text) or data-i18n-title /
   data-i18n-placeholder / data-i18n-aria-label (attributes). Dynamic
   strings go through BTI18N.t(key, params): one whole sentence per key
   with named {placeholders}, plain text only. Markup stays in the
   calling code, which passes the result through esc() before it goes
   into html; values are inserted into the sentence, so other languages
   can reorder words freely. */
'use strict';
(function () {
  var locales = window.BASALT_LOCALES || {};
  var tags = { en: 'en-US', es: 'es-ES', ru: 'ru-RU', zh: 'zh-CN' };
  var stored = localStorage.getItem('basalt-lang');
  var browser = (navigator.language || '').toLowerCase().split('-')[0];
  var lang = locales[stored] ? stored : locales[browser] ? browser : 'en';
  var dict = locales[lang];

  window.BTI18N = {
    lang: lang,
    tag: tags[lang],
    t: function (key, params) {
      var s = (dict.strings && dict.strings[key]) || key;
      if (params) s = s.replace(/\{(\w+)\}/g, function (m, k) { return params[k] != null ? params[k] : m; });
      return s;
    },
    stateLabel: function (state) {
      var label = dict.states && dict.states[state];
      if (label) return label;
      var base = state || 'idle';
      return base.charAt(0).toUpperCase() + base.slice(1);
    },
    num: function (v, digits) {
      return new Intl.NumberFormat(this.tag, { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 }).format(v);
    },
    date: function (ts, opts) { return new Date(ts).toLocaleDateString(this.tag, opts); }
  };

  // the language picker: one option per loaded dictionary, named by the dictionary itself
  function buildPicker(root) {
    var picker = window.BTPicker.mount(root, { onPick: function (opt) {
      localStorage.setItem('basalt-lang', opt.dataset.v);
      location.reload();
    } });
    picker.label.textContent = locales[lang].name;
    Object.keys(tags).filter(function (c) { return locales[c]; }).forEach(function (c) {
      var b = document.createElement('button'), n = document.createElement('b'), mark = document.createElement('span');
      b.type = 'button'; b.className = 'opt'; b.dataset.v = c; b.setAttribute('role', 'menuitemradio');
      b.setAttribute('aria-checked', String(c === lang));
      n.textContent = locales[c].name;
      if (c === lang) mark.textContent = '\u2713';
      b.append(n, mark);
      picker.pop.append(b);
    });
  }

  function applyStatic() {
    var root = document.getElementById('lang');
    if (root) buildPicker(root);
    document.querySelectorAll('[data-i18n]').forEach(function (el) {
      if (el.childNodes.length === 1 && el.firstChild.nodeType === 3) {
        el.textContent = window.BTI18N.t(el.getAttribute('data-i18n'));
      }
    });
    ['title', 'placeholder', 'aria-label'].forEach(function (attr) {
      document.querySelectorAll('[data-i18n-' + attr + ']').forEach(function (el) {
        el.setAttribute(attr, window.BTI18N.t(el.getAttribute('data-i18n-' + attr)));
      });
    });
  }

  document.documentElement.lang = lang;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', applyStatic);
  else applyStatic();
})();
