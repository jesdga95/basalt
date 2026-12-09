/* Web UI language support.

   The page head loads the dictionary with a classic <script> tag
   (web/i18n-en.js) before this file, and both run before the deferred
   app/monitor scripts, so BTI18N is ready when they start - no
   document.write, no fetching. English is the only locale for now;
   adding one means shipping an i18n-<code>.js in the same
   BASALT_LOCALES shape, loading it before this file, and selecting it
   here.

   Static labels opt in with data-i18n (text) or data-i18n-title /
   data-i18n-placeholder / data-i18n-aria-label (attributes). Dynamic
   strings go through BTI18N.t(key, params): one whole sentence per key
   with named {placeholders}, plain text only - markup stays in the
   calling code and values are inserted into the sentence, so other
   languages can reorder words freely. */
'use strict';
(function () {
  var dict = (window.BASALT_LOCALES || {}).en || { strings: {}, states: {} };

  window.BTI18N = {
    lang: 'en',
    tag: 'en-US',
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

  function applyStatic() {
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

  document.documentElement.lang = 'en';
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', applyStatic);
  else applyStatic();
})();
