/*
 * Facet Assistant — a grounded chat for questions about valuations,
 * price drivers, and deals. Every number it states comes from the loaded
 * model metadata and the scored sample, never from invention.
 *
 * Two answer paths:
 *   • Gemini  — used when the visitor has saved an API key; replies in the
 *               visitor's own language on any topic within guardrails.
 *   • Local   — a grounded engine that reads the model and catalogue directly
 *               and answers offline. Used whenever no key is set.
 */
import { CUT, COLOR, CLARITY } from "./model.js";

const usd = (n) => "$" + Math.round(n).toLocaleString("en-US");
const KEY_STORE = "facet-gemini-key";
const GEMINI_MODEL = "gemini-2.0-flash";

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
function bestDeals(n = 3) {
  return [...ctx.stones]
    .filter((s) => s.ratio > 0 && s.ratio < 1)
    .sort((a, b) => a.ratio - b.ratio)
    .slice(0, n);
}

/** Pull a described diamond out of free text, falling back to the typical stone. */
function parseDiamond(text) {
  const s = text.toLowerCase();
  const d = { ...ctx.baseline };
  let found = false;

  const car = s.match(/(\d+(?:\.\d+)?)\s*(?:ct|carat|carats|قيراط|克拉|キャラット|克拉|каратов?|quilates?|karat)/);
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

/* ============================================================
   Local intent routing
   ============================================================ */
function localAnswer(text) {
  const s = text.toLowerCase().trim();
  const f = facts();

  if (!onTopic(s) && !parseDiamond(text).found) return { offTopic: true };

  // Valuation of a specific described diamond
  if (/(worth|value|valu|price|cost|appraise|estimate|how much)/.test(s)) {
    const { d, found } = parseDiamond(text);
    if (found || /this|that|above|my/.test(s)) {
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
      };
    }
  }

  // Price drivers / the four Cs
  if (/(driver|drives|factor|affect|influence|matter|important|four c|4 c|carat|cut|colou?r|clarity|size)/.test(s)) {
    const ranked = f.drivers.map((d, i) => `${i + 1}. ${d}`).join("\n");
    return {
      text:
        `Across the ${f.nTotal.toLocaleString("en-US")} graded stones, price is driven most by **size** ` +
        `(carat and the physical dimensions x, y, z), then clarity and colour, with cut and the ` +
        `proportions contributing least.\n\nRanked by average SHAP impact:\n${ranked}\n\n` +
        `Open any appraisal to see these drivers priced out in dollars for that exact stone.`,
    };
  }

  // Deals / value
  if (/(deal|bargain|value|under.?priced|cheap|best buy|discount|saving)/.test(s)) {
    const deals = bestDeals(3);
    const lines = deals.map((x) => {
      const saving = x.predicted - x.price;
      return `• ${x.carat.toFixed(2)} ct ${x.cut}, ${x.color}/${x.clarity} — listed ${usd(x.price)}, ` +
             `modelled ${usd(x.predicted)} (saving ${usd(saving)}, value index ${x.ratio.toFixed(2)})`;
    }).join("\n");
    return {
      text:
        `The value index is listed price divided by modelled worth, so anything below 1.00 is ` +
        `priced under what the model expects.\n\nThe strongest values in the current sample:\n${lines}\n\n` +
        `The Deal Finder section lists more, with filters for budget, carat and cut.`,
    };
  }

  // Model / accuracy
  if (/(model|accura|r2|r²|rmse|mae|mape|error|xgboost|how.*work|trained|dataset|data)/.test(s)) {
    return {
      text:
        `Facet uses a **${f.algorithm}** model trained on ${f.nTotal.toLocaleString("en-US")} graded diamonds.\n\n` +
        `On held-out stones it reaches an R² of ${f.r2.toFixed(3)} with a typical error of ${f.mape.toFixed(1)}% ` +
        `(mean absolute error ${usd(f.mae)}). For comparison, a linear baseline reaches R² ${f.baselineR2.toFixed(3)}.\n\n` +
        `The model predicts the log of price from carat, the physical dimensions, and the cut, colour and ` +
        `clarity grades. It runs entirely in your browser, so the live estimates match the API exactly.`,
    };
  }

  // Range / spread of the catalogue
  if (/(range|how many|count|median|average|typical|spread|between)/.test(s)) {
    return {
      text:
        `The scored sample holds ${f.sampleCount.toLocaleString("en-US")} stones ` +
        `from the full ${f.nTotal.toLocaleString("en-US")}.\n` +
        `Listed prices run from ${usd(f.priceMin)} to ${usd(f.priceMax)}, and carats from ` +
        `${f.caratMin.toFixed(2)} to ${f.caratMax.toFixed(2)}.\n` +
        (f.median ? `The median price across the dataset is ${usd(f.median)}.` : ""),
    };
  }

  // Help / what can you do
  if (/(help|what can you|who are you|hello|hi\b|hey|how do|start)/.test(s)) return { text: helpText() };

  // On-topic but unmatched: offer capabilities
  return { text: helpText() };
}

function onTopic(s) {
  const terms = [
    "diamond", "stone", "carat", "cut", "colou", "clarity", "price", "value", "valu", "worth",
    "cost", "deal", "bargain", "appraise", "appraisal", "model", "facet", "gem", "jewel", "ring",
    "quality", "grade", "driver", "factor", "shap", "accura", "dataset", "data", "range", "median",
    "average", "how much", "four c", "4 c", "depth", "table", "fluoresc",
  ];
  return terms.some((t) => s.includes(t));
}

function helpText() {
  return (
    `I answer questions about Facet's diamond valuations using the real model and catalogue. ` +
    `For example:\n\n` +
    `• "What's a 1.2 carat ideal cut, G colour, VS1 worth?"\n` +
    `• "What drives diamond prices the most?"\n` +
    `• "Show me the best deals."\n` +
    `• "How accurate is the model?"\n\n` +
    `Ask in any language and I'll follow along.`
  );
}

/* ============================================================
   Gemini path — true multilingual within guardrails
   ============================================================ */
function groundingBlock() {
  const f = facts();
  const deals = bestDeals(5).map((x) =>
    `${x.carat.toFixed(2)}ct ${x.cut} ${x.color}/${x.clarity}: listed ${usd(x.price)}, modelled ${usd(x.predicted)}, value_index ${x.ratio.toFixed(2)}`
  );
  return [
    `Model: ${f.algorithm}, trained on ${f.nTotal} graded diamonds.`,
    `Held-out metrics: R2=${f.r2}, MAPE=${f.mape}%, MAE=${usd(f.mae)}. Linear baseline R2=${f.baselineR2}.`,
    `Price drivers ranked by average SHAP impact: ${f.drivers.join(" > ")}. Size (carat and x/y/z dimensions) dominates.`,
    f.median ? `Dataset median price: ${usd(f.median)}. Mean carat: ${f.caratMean?.toFixed(2)}.` : "",
    `Scored sample: ${f.sampleCount} stones; prices ${usd(f.priceMin)}–${usd(f.priceMax)}; carats ${f.caratMin.toFixed(2)}–${f.caratMax.toFixed(2)}.`,
    `Value index = listed price / modelled worth; below 1.00 means under-priced.`,
    `Current best values: ${deals.join(" | ")}.`,
    `Ordinal scales (worst to best) — cut: ${CUT.join(" < ")}; colour: ${COLOR.join(" < ")}; clarity: ${CLARITY.join(" < ")}.`,
  ].filter(Boolean).join("\n");
}

async function geminiAnswer(text, history) {
  const key = getKey();
  const system =
    `You are the Facet assistant for a diamond price-intelligence app. ` +
    `Detect the language of the user's message and reply in that same language. ` +
    `Answer only questions about diamonds, their valuation, price drivers, the four Cs, ` +
    `the catalogue, deals, and Facet's model. If asked anything off that topic, briefly decline ` +
    `in the user's language and steer back to diamonds. ` +
    `Use only the figures in the data below; never invent numbers. If a figure isn't given, say so. ` +
    `Keep answers concise and plain. Money is in USD.\n\nDATA:\n${groundingBlock()}`;

  const contents = [];
  for (const h of history.slice(-6)) {
    contents.push({ role: h.role === "user" ? "user" : "model", parts: [{ text: h.text }] });
  }
  contents.push({ role: "user", parts: [{ text }] });

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${encodeURIComponent(key)}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: system }] },
      contents,
      generationConfig: { temperature: 0.3, maxOutputTokens: 600 },
    }),
  });
  if (!res.ok) throw new Error("Gemini request failed: " + res.status);
  const data = await res.json();
  const out = data?.candidates?.[0]?.content?.parts?.map((p) => p.text).join("").trim();
  if (!out) throw new Error("Empty response");
  return out;
}

/* ============================================================
   Language notice for the local (offline) path
   ============================================================ */
const NOTICE = {
  es: "Respondo en inglés sin conexión. Las cifras siguen siendo exactas; añade una clave de Gemini para conversar en tu idioma.",
  fr: "Hors ligne je réponds en anglais. Les chiffres restent exacts ; ajoutez une clé Gemini pour échanger dans votre langue.",
  de: "Offline antworte ich auf Englisch. Die Zahlen stimmen; mit einem Gemini-Schlüssel antworte ich in deiner Sprache.",
  pt: "Offline respondo em inglês. Os números são exatos; adicione uma chave Gemini para conversar no seu idioma.",
  it: "Offline rispondo in inglese. I numeri restano esatti; aggiungi una chiave Gemini per parlare nella tua lingua.",
  ar: "بدون اتصال أرد بالإنجليزية. الأرقام دقيقة؛ أضف مفتاح Gemini للتحدث بلغتك.",
  ru: "Офлайн я отвечаю на английском. Цифры точны; добавьте ключ Gemini, чтобы общаться на вашем языке.",
  zh: "离线时我用英文回答。数字准确无误；添加 Gemini 密钥即可用您的语言交流。",
  ja: "オフラインでは英語で回答します。数値は正確です。Gemini キーを登録するとご希望の言語で会話できます。",
  hi: "ऑफ़लाइन मैं अंग्रेज़ी में उत्तर देता हूँ। आँकड़े सटीक हैं; अपनी भाषा में बात करने के लिए Gemini कुंजी जोड़ें।",
  tr: "Çevrimdışıyken İngilizce yanıt veriyorum. Rakamlar kesin; kendi dilinizde konuşmak için Gemini anahtarı ekleyin.",
};
function detectLang(text) {
  if (/[؀-ۿ]/.test(text)) return "ar";
  if (/[Ѐ-ӿ]/.test(text)) return "ru";
  if (/[぀-ヿ]/.test(text)) return "ja";
  if (/[一-鿿]/.test(text)) return "zh";
  if (/[ऀ-ॿ]/.test(text)) return "hi";
  const s = " " + text.toLowerCase() + " ";
  if (/( el | la | los | qué | cuánto | vale | precio | diamante )/.test(s)) return "es";
  if (/( le | les | combien | vaut | prix | diamant | quel )/.test(s)) return "fr";
  if (/( der | die | das | wie | viel | wert | preis | diamant )/.test(s)) return "de";
  if (/( o | os | quanto | vale | preço | diamante )/.test(s)) return "pt";
  if (/( il | lo | quanto | vale | prezzo | diamante )/.test(s)) return "it";
  if (/( ne | nasıl | kaç | değer | fiyat | elmas )/.test(s)) return "tr";
  return "en";
}

/* ============================================================
   UI
   ============================================================ */
const history = [];
let busy = false;

function $(s) { return document.querySelector(s); }
function getKey() { try { return localStorage.getItem(KEY_STORE) || ""; } catch { return ""; } }
function setKey(v) { try { v ? localStorage.setItem(KEY_STORE, v) : localStorage.removeItem(KEY_STORE); } catch {} }

function wireUI() {
  const launcher = $("#fa-launch");
  const panel = $("#fa-panel");
  const closeBtn = $("#fa-close");
  const form = $("#fa-form");
  const input = $("#fa-input");
  const keyBtn = $("#fa-key-btn");
  const keyRow = $("#fa-key-row");
  const keyInput = $("#fa-key-input");
  const keySave = $("#fa-key-save");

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

  keyInput.value = getKey();
  reflectKeyState();
  keyBtn.addEventListener("click", () => { keyRow.hidden = !keyRow.hidden; if (!keyRow.hidden) keyInput.focus(); });
  keySave.addEventListener("click", () => {
    setKey(keyInput.value.trim());
    keyRow.hidden = true;
    reflectKeyState();
    addMsg("assistant", getKey()
      ? "Gemini key saved in this browser. I'll now reply in your own language."
      : "Gemini key removed. I'll use the offline grounded answers.");
  });

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    input.value = "";
    send(text);
  });

  function reflectKeyState() {
    const on = !!getKey();
    keyBtn.setAttribute("aria-pressed", on ? "true" : "false");
    keyBtn.title = on ? "Gemini connected — multilingual replies on" : "Connect a Gemini API key for replies in any language";
    $("#fa-mode").textContent = on ? "Gemini" : "Offline";
  }
  wireUI._reflect = reflectKeyState;
}

function greet() {
  addMsg("assistant",
    "Hi. I'm the Facet assistant. Ask me what a diamond is worth, what drives its price, " +
    "or where the best values are. I use the live model and catalogue for every answer.");
}

async function send(text) {
  addMsg("user", text);
  history.push({ role: "user", text });
  busy = true;
  const typing = addTyping();

  try {
    let reply;
    if (getKey()) {
      try {
        reply = await geminiAnswer(text, history);
      } catch (err) {
        console.warn(err);
        reply = localWithNotice(text);
      }
    } else {
      reply = localWithNotice(text);
    }
    typing.remove();
    addMsg("assistant", reply);
    history.push({ role: "assistant", text: reply });
  } catch (err) {
    console.error(err);
    typing.remove();
    addMsg("assistant", "Something went wrong answering that. Please try again.");
  } finally {
    busy = false;
  }
}

function localWithNotice(text) {
  const res = localAnswer(text);
  if (res.offTopic) {
    return "I can only help with diamonds — their value, the four Cs, price drivers, the model, and deals. " +
           "Ask me about any of those.";
  }
  const lang = detectLang(text);
  if (lang !== "en" && NOTICE[lang]) return NOTICE[lang] + "\n\n" + res.text;
  return res.text;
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
