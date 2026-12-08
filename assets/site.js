/* AI Infra 超级工厂 — shared page script
   - language toggle (中文 / English), remembered in localStorage
   - topic pages: top bar, title block, related links, prev/next, "learned" marks
   - FA.player(): step-by-step animation player for the figure on each page */
(function () {
  var root = document.documentElement;
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem(k); return v == null ? d : v; } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  };
  root.dataset.lang = store.get("fa-lang", "en") === "zh" ? "zh" : "en";
  root.lang = root.dataset.lang === "zh" ? "zh-CN" : "en";

  var FA = window.FA = {};
  FA.lang = function () { return root.dataset.lang; };
  FA.setLang = function (l) {
    root.dataset.lang = l; root.lang = l === "en" ? "en" : "zh-CN";
    store.set("fa-lang", l);
    document.dispatchEvent(new CustomEvent("fa-lang", { detail: l }));
  };
  FA.L = function (o) { return o == null ? "" : (typeof o === "string" ? o : (o[FA.lang()] || o.zh || "")); };
  FA.esc = function (s) { return String(s).replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); };
  FA.done = function () { try { return JSON.parse(store.get("fa-done", "[]")); } catch (e) { return []; } };
  FA.setDone = function (id, on) {
    var d = FA.done().filter(function (x) { return x !== id; });
    if (on) d.push(id);
    store.set("fa-done", JSON.stringify(d));
  };
  FA.all = function () {
    var out = [];
    (window.FA_DEPTS || []).forEach(function (d, di) {
      d.topics.forEach(function (t, ti) { out.push({ t: t, d: d, no: (di + 1) + "." + (ti + 1) }); });
    });
    return out;
  };
  FA.find = function (id) { return FA.all().filter(function (x) { return x.t.id === id; })[0]; };
  FA.langButtons = function () {
    return '<span class="langbtn" role="group" aria-label="Language"><button type="button" data-l="zh">中文</button><button type="button" data-l="en">EN</button></span>';
  };
  function bindLang(scope) {
    scope.querySelectorAll(".langbtn button").forEach(function (b) {
      b.addEventListener("click", function () { FA.setLang(b.dataset.l); });
    });
  }
  FA.bindLang = bindLang;

  function bi(zh, en) { return '<span class="zh">' + FA.esc(zh) + '</span><span class="en">' + FA.esc(en || zh) + "</span>"; }
  FA.bi = bi;

  function buildTopic() {
    var id = document.body.dataset.topic;
    var all = FA.all();
    var idx = all.findIndex(function (x) { return x.t.id === id; });
    if (idx < 0) return;
    var cur = all[idx], t = cur.t, d = cur.d;
    var main = document.querySelector("main");

    var top = document.createElement("header");
    top.className = "fa-top";
    top.innerHTML = '<a class="home" href="../index.html"><i></i>' + bi("AI Infra 超级工厂", "AI Infra Super Factory") + "</a>" +
      '<span class="crumb"><a href="../index.html#' + d.id + '">' + bi(d.factory + " · " + d.name, d.factory_en + " · " + d.name_en) + "</a></span>" + FA.langButtons();
    document.body.insertBefore(top, document.body.firstChild);

    var tb = document.createElement("section");
    tb.className = "tb";
    tb.innerHTML = '<div class="tb-in"><div>' +
      '<div class="dept"><b style="background:' + d.color + '"></b>' + bi("工位 " + cur.no + " · " + d.factory, "Station " + cur.no + " · " + d.factory_en) + "</div>" +
      "<h1>" + bi(t.t, t.t_en) + "</h1>" +
      '<p class="lead">' + bi(t.f, t.f_en) + "</p></div>" +
      '<div class="grid-block">' +
      "<div>" + bi("部门", "Department") + "</div><div>" + bi(d.name, d.name_en) + "</div>" +
      "<div>" + bi("工厂比喻", "Factory picture") + "</div><div>" + bi(t.f, t.f_en) + "</div>" +
      "<div>" + bi("技术要点", "Key idea") + "</div><div>" + bi(t.s, t.s_en) + "</div>" +
      "<div>" + bi("进度", "Progress") + '</div><div class="prog"></div>' +
      "</div></div>";
    document.body.insertBefore(tb, main);
    document.title = (FA.lang() === "en" ? t.t_en : t.t) + " · AI Infra";

    document.querySelectorAll(".related[data-ids]").forEach(function (r) {
      r.innerHTML = r.dataset.ids.split(",").map(function (x) {
        var f = FA.find(x.trim()); if (!f) return "";
        return '<a href="' + f.t.id + '.html">' + bi(f.t.t, f.t.t_en) + "</a>";
      }).join("");
    });

    var prev = all[idx - 1], next = all[idx + 1];
    var pg = document.createElement("nav");
    pg.className = "pager";
    pg.innerHTML =
      (prev ? '<a href="' + prev.t.id + '.html"><small>' + bi("← 上一站 " + prev.no, "← Previous " + prev.no) + "</small>" + bi(prev.t.t, prev.t.t_en) + "</a>" : '<a href="../index.html"><small>←</small>' + bi("回到地图", "Back to map") + "</a>") +
      '<button type="button" class="learn"></button>' +
      (next ? '<a class="nx" href="' + next.t.id + '.html"><small>' + bi("下一站 " + next.no + " →", "Next " + next.no + " →") + "</small>" + bi(next.t.t, next.t.t_en) + "</a>" : '<a class="nx" href="../index.html"><small>→</small>' + bi("回到地图", "Back to map") + "</a>");
    main.after(pg);
    var lb = pg.querySelector(".learn");
    function paint() {
      var on = FA.done().indexOf(id) >= 0;
      lb.classList.toggle("done", on);
      lb.innerHTML = on ? bi("✓ 已掌握", "✓ Learned") : bi("标记为已掌握", "Mark as learned");
      tb.querySelector(".prog").innerHTML = bi("已掌握 " + FA.done().length + " / " + all.length, FA.done().length + " / " + all.length + " learned");
    }
    lb.addEventListener("click", function () { FA.setDone(id, FA.done().indexOf(id) < 0); paint(); });
    paint();
    bindLang(top);
    document.addEventListener("fa-lang", function () { document.title = (FA.lang() === "en" ? t.t_en : t.t) + " · AI Infra"; });
  }

  /* FA.player(selectorOrEl, {steps:[{zh,en}], render:function(i){}, interval:2600})
     The element must contain <div class="stage"><svg ...></svg></div>.
     render(i) puts the drawing into the state of step i (use CSS transitions for motion). */
  FA.player = function (sel, o) {
    var box = typeof sel === "string" ? document.querySelector(sel) : sel;
    if (!box) return;
    var n = o.steps.length, i = 0, timer = null;
    var reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    var ctrl = document.createElement("div");
    ctrl.className = "ctrl";
    ctrl.innerHTML = '<button type="button" class="play"></button><button type="button" class="pv" aria-label="previous step">‹</button><button type="button" class="nx" aria-label="next step">›</button><button type="button" class="rs">' + bi("重来", "Reset") + '</button><span class="dots">' + o.steps.map(function (_, k) { return '<i data-k="' + k + '" title="' + (k + 1) + '"></i>'; }).join("") + "</span>";
    var cap = document.createElement("div");
    cap.className = "cap"; cap.setAttribute("aria-live", "polite");
    box.appendChild(ctrl); box.appendChild(cap);
    var pb = ctrl.querySelector(".play");
    function paintPlay() { pb.innerHTML = timer ? bi("❚❚ 暂停", "❚❚ Pause") : bi("▶ 播放", "▶ Play"); }
    function show(k) {
      i = ((k % n) + n) % n;
      try { o.render(i); } catch (e) { console.error(e); }
      cap.innerHTML = "<b>" + (i + 1) + "/" + n + "</b>" + FA.esc(FA.L(o.steps[i]));
      ctrl.querySelectorAll(".dots i").forEach(function (d, k) { d.classList.toggle("on", k === i); });
    }
    function stop() { clearInterval(timer); timer = null; paintPlay(); }
    function play() { if (timer) return; timer = setInterval(function () { if (i === n - 1 && o.loop === false) { stop(); return; } show(i + 1); }, o.interval || 2600); paintPlay(); }
    pb.addEventListener("click", function () { timer ? stop() : play(); });
    ctrl.querySelector(".pv").addEventListener("click", function () { stop(); show(i - 1); });
    ctrl.querySelector(".nx").addEventListener("click", function () { stop(); show(i + 1); });
    ctrl.querySelector(".rs").addEventListener("click", function () { stop(); show(0); });
    ctrl.querySelectorAll(".dots i").forEach(function (d) { d.addEventListener("click", function () { stop(); show(+d.dataset.k); }); });
    document.addEventListener("fa-lang", function () { show(i); });
    show(0); paintPlay();
    if (!reduce && "IntersectionObserver" in window) {
      var seen = false;
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting && !seen) { seen = true; play(); } });
      }, { threshold: 0.4 });
      io.observe(box);
    }
    return { show: show, play: play, stop: stop };
  };

  /* tiny SVG helper: FA.svg('rect',{x:1,y:2}) -> element */
  FA.svg = function (tag, attrs, parent) {
    var el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) { if (k === "text") el.textContent = attrs[k]; else el.setAttribute(k, attrs[k]); }
    if (parent) parent.appendChild(el);
    return el;
  };

  document.addEventListener("DOMContentLoaded", function () {
    if (document.body.dataset.topic) buildTopic();
  });
})();
