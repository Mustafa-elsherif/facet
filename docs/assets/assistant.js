/*
 * Facet Assistant — a grounded chat for questions about valuations,
 * price drivers, and deals. Every number it states comes from the loaded
 * model metadata and the scored sample, never from invention.
 *
 * Two answer paths:
 *   • Backend — when a Facet API base is configured (window.FACET_API_BASE),
 *               the message is sent to the server, which talks to Gemini using
 *               a key held only in a server environment variable. The browser
 *               never sees or stores any key.
 *   • Offline — a grounded engine that reads the model and catalogue directly
 *               and answers in the browser. This is the default, and it is what
 *               the static live site (no backend) always uses.
 */
import { CUT, COLOR, CLARITY } from "./model.js";

const usd = (n) => "$" + Math.round(n).toLocaleString("en-US");

/* Optional backend. Undefined on the static site → the offline engine is used. */
const API_BASE = (typeof window !== "undefined" && window.FACET_API_BASE) || "";

/* The four things the assistant can always help with, offered as buttons. */
const MENU = [
  { label: "Value a diamond", query: "value a 1 carat ideal cut G colour VS1 diamond" },
  { label: "What drives price", query: "what drives diamond prices" },
  { label: "Best deals", query: "show me the best deals" },
  { label: "About the model", query: "how accurate is the model" },
];

let ctx = null; // { engine, meta, stones, residStd, baseline }

/* ============================================================
   Public entry
   ============================================================ */
export function initAssistant(context) {
  ctx = context;
  wireUI();
  greet();
}

/* ============================================================
   Grounded facts, computed from real data
   ============================================================ */
function facts() {
  const m = ctx.meta;
  const p = m.metrics.primary;
  const stones = ctx.stones;
  const prices = stones.map((s) => s.price);
  const carats = stones.map((s) => s.carat);
  const drivers = Object.entries(m.shap_global || m.importance)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
  return {
    algorithm: p.algorithm,
    r2: p.r2,
    mae: p.mae,
    mape: p.mape,
    baselineR2: m.metrics.baseline.r2,
    nTotal: m.n_total,
    median: m.reference?.median_price,
    caratMean: m.reference?.carat_mean,
    sampleCount: stones.length,
    priceMin: Math.min(...prices),
    priceMax: Math.max(...prices),
    caratMin: Math.min(...carats),
    caratMax: Math.max(...carats),
    drivers,
  };
}

/** Top under-priced stones (listed below modelled worth). */
function bestDeals(n = 3, maxPrice = Infinity, minCarat = 0) {
  return [...ctx.stones]
    .filter((s) => s.ratio > 0 && s.ratio < 1 && s.price <= maxPrice && s.carat >= minCarat)
    .sort((a, b) => a.ratio - b.ratio)
    .slice(0, n);
}

/** Pull a described diamond out of free text, falling back to the typical stone. */
function parseDiamond(text) {
  const s = text.toLowerCase();
  const d = { ...ctx.baseline };
  let found = false;

  const car = s.match(/(\d+(?:\.\d+)?)\s*(?:ct|carat|carats|قيراط|قيراط?|كارات|克拉|キャラット|каратов?|quilates?|karat)/);
  const bare = car ? null : s.match(/\b(\d\.\d{1,2})\b/);
  if (car) { d.carat = clampCarat(+car[1]); found = true; }
  else if (bare) { d.carat = clampCarat(+bare[1]); found = true; }

  const cutWords = { ideal: "Ideal", premium: "Premium", "very good": "Very Good", good: "Good", fair: "Fair" };
  for (const [w, v] of Object.entries(cutWords)) if (s.includes(w)) { d.cut = v; found = true; break; }

  const col = s.match(/\bcolou?r\s+([d-j])\b/) || s.match(/\b([d-j])\s+colou?r\b/) || s.match(/\b([d-j])\s+(?:color|grade)\b/);
  if (col && COLOR.includes(col[1].toUpperCase())) { d.color = col[1].toUpperCase(); found = true; }

  for (const cl of CLARITY) if (new RegExp("\\b" + cl.toLowerCase() + "\\b").test(s)) { d.clarity = cl; found = true; break; }

  return { d, found };
}
function clampCarat(c) { return Math.min(3.5, Math.max(0.2, c)); }

/**
 * Pull a budget (a plain money amount) out of text — e.g. "6000", "$6,000",
 * "around 5k", "budget 4000". Returns a number in USD, or null.
 */
function extractBudget(text) {
  const s = text.toLowerCase();
  const m = s.match(/\$?\s*(\d[\d,٬\s]*(?:\.\d+)?)\s*(k|thousand|ألف|الف)?/);
  if (!m) return null;
  let n = parseFloat(m[1].replace(/[,\s٬]/g, ""));
  if (isNaN(n)) return null;
  if (m[2]) n *= 1000;
  return n >= 200 && n <= 500000 ? Math.round(n) : null;
}

/** True when the message is, in effect, just a number (optionally with budget words/symbols). */
function isBudgetOnly(text) {
  const stripped = text
    .toLowerCase()
    .replace(/[$,٬]/g, " ")
    .replace(/\b(budget|around|about|approx|approximately|under|below|less than|up to|max|maximum|price|cost|for|my|is|of|k|thousand|ألف|الف|حوالي|تحت|اقل|أقل|ميزانية|ب)\b/g, " ")
    .replace(/[\d.\s]/g, "")
    .trim();
  return stripped.length === 0 && /\d/.test(text);
}

/* ============================================================
   Keyword tables (English + common synonyms + simple Arabic)
   ============================================================ */
const RX = {
  valuation: /(worth|value|valu|price|pricing|cost|how much|whats it|what's it|appraise|appraisal|estimate|evaluat|quote|سعر|قيمة|كم|بكام|قديش|يسوى|تكلفة|ثمن)/,
  drivers: /(driver|drives|factor|affect|influence|matter|important|four ?c|4 ?c|what makes|why.*(expensive|cost|price)|carat|cut|colou?r|clarity|size|العوامل|يؤثر|ليش|ليه|لماذا|احجام|الحجم)/,
  deals: /(deal|deals|bargain|under.?priced|cheap|cheaper|affordable|budget|best buy|best value|good value|discount|saving|good price|value index|رخيص|ارخص|أرخص|عرض|عروض|صفقة|وفر|وفير)/,
  model: /(model|accura|r2|r²|rmse|\bmae\b|mape|error|xgboost|how.*work|trained|train|dataset|data\b|algorithm|الموديل|النموذج|دقة|البيانات|الخوارزم)/,
  stats: /(range|how many|count|median|average|mean|typical|spread|between|اكبر|اصغر|متوسط|عدد)/,
  help: /(help|what can you|who are you|hello|\bhi\b|\bhey\b|\byo\b|menu|option|start|salam|مرحبا|أهلا|اهلا|سلام|مساعدة|ايش|وش)/,
};

/* ============================================================
   Local (offline) intent routing
   Returns { text, choices? } or { offTopic: true }.
   ============================================================ */
function localAnswer(text) {
  const s = text.toLowerCase().trim();
  const f = facts();

  // A bare number is almost always a budget: interpret it, don't refuse.
  if (isBudgetOnly(text)) {
    const b = extractBudget(text);
    if (b) return budgetAnswer(b);
  }

  const described = parseDiamond(text);
  const topical = onTopic(s) || described.found || extractBudget(text) != null;

  // Valuation of a specific described diamond.
  if (RX.valuation.test(s) || described.found) {
    if (described.found || /\b(this|that|above|my|it)\b/.test(s)) {
      return valuationAnswer(described.d);
    }
  }

  // Budget mentioned alongside words ("something under 6000", "deals around 5k").
  const budget = extractBudget(text);
  if (budget && (RX.deals.test(s) || /under|below|around|budget|less than|up to/.test(s))) {
    return budgetAnswer(budget);
  }

  if (RX.drivers.test(s) && !RX.valuation.test(s)) return driversAnswer(f);
  if (RX.deals.test(s)) return budgetAnswer(null);
  if (RX.model.test(s)) return modelAnswer(f);
  if (RX.stats.test(s)) return statsAnswer(f);
  if (RX.help.test(s)) return { text: helpText(), choices: MENU };

  // Off-topic and nothing diamond-ish to latch onto: steer back, with buttons.
  if (!topical) return { offTopic: true };

  // On-topic but unmatched / ambiguous: ask a short clarifying question + buttons.
  return {
    text: "I can help with that. What would you like to look at?",
    choices: MENU,
  };
}

function valuationAnswer(d) {
  const v = ctx.engine.valuation(d, ctx.residStd);
  const ex = ctx.engine.explain(d, ctx.baseline);
  const top = ex.contributions.slice(0, 3)
    .map((c) => `${c.feature} ${c.impact >= 0 ? "+" : "−"}${usd(Math.abs(c.impact))}`)
    .join(", ");
  return {
    text:
      `A ${d.carat.toFixed(2)} ct ${d.cut}, colour ${d.color}, clarity ${d.clarity} stone ` +
      `has an estimated fair value of **${usd(v.price)}**.\n` +
      `The model puts it most likely between ${usd(v.low)} and ${usd(v.high)}.\n\n` +
      `Biggest drivers versus a typical stone: ${top}.`,
    choices: [
      { label: "What drives this", query: "what drives diamond prices" },
      { label: "Find deals like this", query: `best deals under ${Math.round(v.high)}` },
    ],
  };
}

function driversAnswer(f) {
  const ranked = f.drivers.map((d, i) => `${i + 1}. ${d}`).join("\n");
  return {
    text:
      `Across the ${f.nTotal.toLocaleString("en-US")} graded stones, price is driven most by **size** ` +
      `(carat and the physical dimensions x, y, z), then clarity and colour, with cut and the ` +
      `proportions contributing least.\n\nRanked by average SHAP impact:\n${ranked}\n\n` +
      `Open any appraisal to see these drivers priced out in dollars for that exact stone.`,
    choices: [
      { label: "Value a diamond", query: "value a 1 carat ideal cut G colour VS1 diamond" },
      { label: "Best deals", query: "show me the best deals" },
    ],
  };
}

/** Budget === null → overall best deals; otherwise best values at/under the budget. */
function budgetAnswer(budget) {
  const deals = budget ? bestDeals(3, budget) : bestDeals(3);
  const intro = budget
    ? `Around a **${usd(budget)}** budget, the strongest values listed at or below that price are:`
    : `The value index is listed price divided by modelled worth, so anything below 1.00 is ` +
      `priced under what the model expects. The strongest values in the current sample:`;
  const lines = deals.length
    ? deals.map((x) => {
        const saving = x.predicted - x.price;
        return `• ${x.carat.toFixed(2)} ct ${x.cut}, ${x.color}/${x.clarity}, listed ${usd(x.price)}, ` +
               `modelled ${usd(x.predicted)} (saving ${usd(saving)}, value index ${x.ratio.toFixed(2)})`;
      }).join("\n")
    : "No clearly under-priced stones in that range in the current sample. Try a higher budget.";
  return {
    text: `${intro}\n${lines}\n\nThe Deal Finder section has more, with filters for budget, carat and cut.`,
    choices: [
      { label: "Value a diamond", query: "value a 1 carat ideal cut G colour VS1 diamond" },
      { label: "What drives price", query: "what drives diamond prices" },
    ],
  };
}

function modelAnswer(f) {
  return {
    text:
      `Facet uses a **${f.algorithm}** model trained on ${f.nTotal.toLocaleString("en-US")} graded diamonds.\n\n` +
      `On held-out stones it reaches an R² of ${f.r2.toFixed(3)} with a typical error of ${f.mape.toFixed(1)}% ` +
      `(mean absolute error ${usd(f.mae)}). For comparison, a linear baseline reaches R² ${f.baselineR2.toFixed(3)}.\n\n` +
      `The model predicts the log of price from carat, the physical dimensions, and the cut, colour and ` +
      `clarity grades. It runs entirely in your browser, so the live estimates match the API exactly.`,
    choices: [
      { label: "What drives price", query: "what drives diamond prices" },
      { label: "Value a diamond", query: "value a 1 carat ideal cut G colour VS1 diamond" },
    ],
  };
}

function statsAnswer(f) {
  return {
    text:
      `The scored sample holds ${f.sampleCount.toLocaleString("en-US")} stones ` +
      `from the full ${f.nTotal.toLocaleString("en-US")}.\n` +
      `Listed prices run from ${usd(f.priceMin)} to ${usd(f.priceMax)}, and carats from ` +
      `${f.caratMin.toFixed(2)} to ${f.caratMax.toFixed(2)}.\n` +
      (f.median ? `The median price across the dataset is ${usd(f.median)}.` : ""),
    choices: MENU,
  };
}

function onTopic(s) {
  const terms = [
    "diamond", "stone", "carat", "cut", "colou", "clarity", "price", "value", "valu", "worth",
    "cost", "deal", "bargain", "appraise", "appraisal", "model", "facet", "gem", "jewel", "ring",
    "quality", "grade", "driver", "factor", "shap", "accura", "dataset", "data", "range", "median",
    "average", "how much", "four c", "4 c", "depth", "table", "fluoresc", "budget", "cheap",
    // simple Arabic
    "الماس", "ماس", "سعر", "قيمة", "رخيص", "عرض", "قيراط", "فص",
  ];
  return terms.some((t) => s.includes(t));
}

function helpText() {
  return (
    `I answer questions about Facet's diamond valuations using the real model and catalogue. ` +
    `Pick one below, or just type. Even a budget like "6000" works.`
  );
}

/* ============================================================
   Backend path — Gemini with a server-side key (optional)
   ============================================================ */
async function backendAnswer(text, hist) {
  const res = await fetch(`${API_BASE.replace(/\/$/, "")}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: text, history: hist.slice(-6) }),
  });
  if (!res.ok) throw new Error("Chat request failed: " + res.status);
  const data = await res.json();
  const out = (data.reply || "").trim();
  if (!out) throw new Error("Empty response");
  return out;
}

/* ============================================================
   Language. The Gemini backend answers fully in any language; here,
   offline, the conversational replies are translated and the valuation
   numbers (which are language neutral) stay exact from the model.
   ============================================================ */
const T = {
  en: {
    greeting: "I answer questions about Facet's diamond valuations using the real model and catalogue. Pick one below, or just type. Even a budget like 6000 works.",
    offtopic: "I can only help with diamonds: their value, the four Cs, price drivers, the model, and deals. Pick one below to get going.",
    lead: "",
  },
  ar: {
    greeting: "أجيب عن أسئلتك حول تقييمات الماس في Facet باستخدام النموذج والكتالوج الحقيقيين. اختر من الأزرار بالأسفل، أو اكتب مباشرة. حتى ميزانية مثل 6000 تكفي.",
    offtopic: "يمكنني المساعدة في الماس فقط: قيمته، ومعايير الجودة الأربعة، والعوامل المؤثرة في السعر، والنموذج، والعروض. اختر من الأسفل للبدء.",
    lead: "إليك ما يوضحه النموذج:",
  },
  fr: {
    greeting: "Je réponds à vos questions sur les estimations de diamants de Facet à partir du modèle et du catalogue réels. Choisissez ci-dessous, ou écrivez simplement. Même un budget comme 6000 suffit.",
    offtopic: "Je peux seulement vous aider sur les diamants : leur valeur, les quatre C, les facteurs de prix, le modèle et les bonnes affaires. Choisissez ci-dessous pour commencer.",
    lead: "Voici ce que montre le modèle :",
  },
  es: {
    greeting: "Respondo preguntas sobre las valoraciones de diamantes de Facet con el modelo y el catálogo reales. Elige una opción abajo o escribe directamente. Incluso un presupuesto como 6000 sirve.",
    offtopic: "Solo puedo ayudarte con diamantes: su valor, las cuatro C, los factores de precio, el modelo y las ofertas. Elige una opción abajo para empezar.",
    lead: "Esto es lo que muestra el modelo:",
  },
  de: {
    greeting: "Ich beantworte Fragen zu den Diamantbewertungen von Facet auf Basis des echten Modells und Katalogs. Wählen Sie unten eine Option oder schreiben Sie einfach. Schon ein Budget wie 6000 genügt.",
    offtopic: "Ich kann nur bei Diamanten helfen: ihrem Wert, den vier C, den Preisfaktoren, dem Modell und den Angeboten. Wählen Sie unten eine Option, um zu starten.",
    lead: "Das zeigt das Modell:",
  },
  pt: {
    greeting: "Respondo a perguntas sobre as avaliações de diamantes do Facet usando o modelo e o catálogo reais. Escolha uma opção abaixo ou escreva diretamente. Até um orçamento como 6000 serve.",
    offtopic: "Só posso ajudar com diamantes: o seu valor, os quatro C, os fatores de preço, o modelo e as ofertas. Escolha uma opção abaixo para começar.",
    lead: "Isto é o que o modelo mostra:",
  },
  it: {
    greeting: "Rispondo a domande sulle valutazioni dei diamanti di Facet usando il modello e il catalogo reali. Scegli qui sotto oppure scrivi direttamente. Va bene anche solo un budget come 6000.",
    offtopic: "Posso aiutarti solo con i diamanti: il loro valore, le quattro C, i fattori di prezzo, il modello e le offerte. Scegli qui sotto per iniziare.",
    lead: "Ecco cosa mostra il modello:",
  },
  ru: {
    greeting: "Я отвечаю на вопросы об оценке бриллиантов в Facet на основе реальной модели и каталога. Выберите вариант ниже или просто напишите. Подойдёт даже бюджет вроде 6000.",
    offtopic: "Я помогаю только с бриллиантами: их стоимость, четыре C, факторы цены, модель и выгодные предложения. Выберите вариант ниже, чтобы начать.",
    lead: "Вот что показывает модель:",
  },
  zh: {
    greeting: "我可以根据真实的模型和目录回答有关 Facet 钻石估价的问题。请在下方选择，或直接输入。即使只输入像 6000 这样的预算也可以。",
    offtopic: "我只能帮助与钻石有关的问题：价值、4C、价格影响因素、模型以及优惠。请在下方选择开始。",
    lead: "以下是模型的结果：",
  },
  ja: {
    greeting: "Facet のダイヤモンド査定について、実際のモデルとカタログに基づいてお答えします。下から選ぶか、そのまま入力してください。6000 のような予算だけでも大丈夫です。",
    offtopic: "お手伝いできるのはダイヤモンドに関することだけです。価値、4C、価格の要因、モデル、お得な情報など。下から選んで始めてください。",
    lead: "モデルの結果は次のとおりです:",
  },
  hi: {
    greeting: "मैं असली मॉडल और कैटलॉग के आधार पर Facet के हीरे के मूल्यांकन से जुड़े सवालों के जवाब देता हूं। नीचे से चुनें या सीधे लिखें। 6000 जैसा बजट भी काफी है।",
    offtopic: "मैं केवल हीरों में मदद कर सकता हूं: उनका मूल्य, चार C, कीमत के कारक, मॉडल और बेहतरीन सौदे। शुरू करने के लिए नीचे से चुनें।",
    lead: "मॉडल यह दिखाता है:",
  },
};
function tr(lang, key) { return (T[lang] && T[lang][key] != null) ? T[lang][key] : T.en[key]; }
function detectLang(text) {
  if (/[؀-ۿ]/.test(text)) return "ar";
  if (/[Ѐ-ӿ]/.test(text)) return "ru";
  if (/[가-힯]/.test(text)) return "ko";
  if (/[぀-ヿ]/.test(text)) return "ja";
  if (/[一-鿿]/.test(text)) return "zh";
  if (/[ऀ-ॿ]/.test(text)) return "hi";
  const s = " " + text.toLowerCase() + " ";
  const hints = {
    fr: [" le ", " la ", " les ", " combien ", " vaut ", " prix ", " diamant ", " quel ", " pour "],
    es: [" el ", " la ", " qué ", " cuánto ", " vale ", " precio ", " diamante ", " para "],
    de: [" der ", " die ", " wie ", " viel ", " wert ", " preis ", " diamant "],
    pt: [" o ", " quanto ", " vale ", " preço ", " diamante ", " para "],
    it: [" il ", " quanto ", " vale ", " prezzo ", " diamante ", " per "],
  };
  let best = "en", bestN = 0;
  for (const [l, ws] of Object.entries(hints)) {
    const n = ws.filter((w) => s.includes(w)).length;
    if (n > bestN) { bestN = n; best = l; }
  }
  return best;
}

/* ============================================================
   UI
   ============================================================ */
const history = [];
let busy = false;

function $(s) { return document.querySelector(s); }

function wireUI() {
  const launcher = $("#fa-launch");
  const panel = $("#fa-panel");
  const closeBtn = $("#fa-close");
  const form = $("#fa-form");
  const input = $("#fa-input");

  $("#fa-mode").textContent = API_BASE ? "Online" : "Offline";

  const open = () => {
    panel.hidden = false;
    launcher.setAttribute("aria-expanded", "true");
    setTimeout(() => input.focus(), 60);
  };
  const close = () => {
    panel.hidden = true;
    launcher.setAttribute("aria-expanded", "false");
    launcher.focus();
  };
  launcher.addEventListener("click", () => (panel.hidden ? open() : close()));
  closeBtn.addEventListener("click", close);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) close(); });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    input.value = "";
    send(text);
  });
}

function greet() {
  addMsg("assistant",
    "Hi. I'm the Facet assistant. Ask me what a diamond is worth, what drives its price, " +
    "or where the best values are. I use the live model and catalogue for every answer.");
  addChoices(MENU);
}

async function send(text, displayText) {
  addMsg("user", displayText || text);
  history.push({ role: "user", text });
  busy = true;
  const typing = addTyping();

  try {
    let reply;
    if (API_BASE) {
      try {
        reply = await backendAnswer(text, history);
      } catch (err) {
        console.warn(err);
        reply = localWithNotice(text);
      }
    } else {
      reply = localWithNotice(text);
    }
    typing.remove();
    if (typeof reply === "string") {
      addMsg("assistant", reply);
      history.push({ role: "assistant", text: reply });
    } else {
      addMsg("assistant", reply.text);
      history.push({ role: "assistant", text: reply.text });
      if (reply.choices) addChoices(reply.choices);
    }
  } catch (err) {
    console.error(err);
    typing.remove();
    addMsg("assistant", "Something went wrong answering that. Please try again.");
    addChoices(MENU);
  } finally {
    busy = false;
  }
}

/** Offline answer, returned as { text, choices? } so it is never a dead end. */
function localWithNotice(text) {
  const lang = detectLang(text);
  const s = text.toLowerCase().trim();
  // A bare greeting or help request answers fully in the user's language.
  if (RX.help.test(s) && !RX.valuation.test(s) && !RX.drivers.test(s) &&
      !RX.deals.test(s) && !RX.model.test(s) && !RX.stats.test(s)) {
    return { text: tr(lang, "greeting"), choices: MENU };
  }
  const res = localAnswer(text);
  if (res.offTopic) {
    return { text: tr(lang, "offtopic"), choices: MENU };
  }
  // Grounded data answers open in the user's language; the figures stay exact.
  const lead = lang !== "en" ? tr(lang, "lead") : "";
  const body = lead ? lead + "\n\n" + res.text : res.text;
  return { text: body, choices: res.choices };
}

/* ---------- message rendering ---------- */
function addMsg(role, text) {
  const log = $("#fa-log");
  const el = document.createElement("div");
  el.className = "fa-msg fa-" + role;
  el.innerHTML = format(text);
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}
function addChoices(choices) {
  if (!choices || !choices.length) return;
  const log = $("#fa-log");
  const wrap = document.createElement("div");
  wrap.className = "fa-choices";
  choices.forEach((c) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "fa-choice";
    b.textContent = c.label;
    b.addEventListener("click", () => {
      if (busy) return;
      wrap.remove();
      send(c.query, c.label);
    });
    wrap.appendChild(b);
  });
  log.appendChild(wrap);
  log.scrollTop = log.scrollHeight;
  return wrap;
}
function addTyping() {
  const log = $("#fa-log");
  const el = document.createElement("div");
  el.className = "fa-msg fa-assistant fa-typing";
  el.innerHTML = "<span></span><span></span><span></span>";
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}
function format(text) {
  const esc = text
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return esc
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\n/g, "<br>");
}
