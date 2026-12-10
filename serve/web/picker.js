/* The header dropdown shared by the model picker (app.js) and the language picker (i18n.js).
   BTPicker.mount(root, { onPick }) fills root with a button and a .pop panel and wires
   open and close, Escape, the arrow keys and the outside click. The caller puts .opt buttons
   in pop; onPick(opt) runs after a click on an enabled one, with the panel already closed. */
window.BTPicker = {
  mount: function (root, o) {
    var btn = document.createElement('button');
    btn.type = 'button'; btn.setAttribute('aria-haspopup', 'true'); btn.setAttribute('aria-expanded', 'false');
    btn.append(document.createElement('span'));
    var pop = document.createElement('div');
    pop.className = 'pop'; pop.setAttribute('role', 'menu');
    root.append(btn, pop);
    function live() { return Array.prototype.filter.call(pop.children, function (b) { return !b.disabled; }); }
    function first() { return pop.querySelector('[aria-checked="true"]:not(:disabled)') || live()[0]; }
    function open(on) {
      if (on) root.setAttribute('data-open', ''); else root.removeAttribute('data-open');
      btn.setAttribute('aria-expanded', String(on));
    }
    btn.onclick = function () {
      var on = !root.hasAttribute('data-open');
      open(on);
      if (on && first()) first().focus();
    };
    pop.onclick = function (e) {
      var opt = e.target.closest('.opt');
      if (!opt || opt.disabled) return;
      open(false); btn.focus();
      if (o && o.onPick) o.onPick(opt);
    };
    root.onkeydown = function (e) {
      var opts = live(), k = opts.indexOf(document.activeElement);
      if (e.key === 'Escape') { open(false); btn.focus(); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        if (!root.hasAttribute('data-open')) { open(true); if (first()) first().focus(); return; }
        if (opts.length) opts[(k + (e.key === 'ArrowDown' ? 1 : -1) + opts.length) % opts.length].focus();
      }
    };
    document.addEventListener('click', function (e) { if (!root.contains(e.target)) open(false); });
    return { btn: btn, pop: pop, label: btn.firstElementChild, open: open };
  }
};
