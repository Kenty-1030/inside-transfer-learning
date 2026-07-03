// viz/nav.js — 全ビューア共通のページ内ナビ。現在ページをハイライトする。依存なし。
(() => {
  const pages = [
    ['pretraining.html', '① 事前学習'],
    ['finetune-vs-scratch.html', '② FT vs スクラッチ'],
    ['freezing.html', '③ 層の凍結と忘却'],
  ];
  const here = location.pathname.split('/').pop();
  const nav = document.createElement('nav');
  nav.className = 'site';
  nav.innerHTML =
    '<a class="home" href="../index.html">← 学習の地図</a>' +
    pages.map(([f, t]) =>
      `<a href="${f}"${f === here ? ' class="here"' : ''}>${t}</a>`
    ).join('');
  const wrap = document.querySelector('.wrap');
  (wrap || document.body).prepend(nav);
})();
