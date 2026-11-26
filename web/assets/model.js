/*
 * Facet — in-browser scoring engine.
 * Walks the exact trained XGBoost trees exported by ml/train.py.
 * float32 casting (Math.fround) reproduces the server prediction bit-for-bit.
 */
export const CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"];
export const COLOR = ["J", "I", "H", "G", "F", "E", "D"];
export const CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"];
export const FEATURES = ["carat", "depth", "table", "x", "y", "z", "cut", "color", "clarity"];

const f32 = Math.fround;

export class FacetEngine {
  constructor(bundle) {
    this.baseScore = bundle.base_score;
    this.trees = bundle.trees;
    this.index = {};
    // pre-index every tree's nodes by id for O(1) traversal
    this.trees.forEach((t, ti) => {
      const map = {};
      const stack = [t];
      while (stack.length) {
        const n = stack.pop();
        map[n.nodeid] = n;
        if (n.children) stack.push(...n.children);
      }
      this.index[ti] = map;
    });
    this.fidx = {};
    FEATURES.forEach((f, i) => (this.fidx[f] = i));
  }

  _walk(tree, map, x) {
    let n = tree;
    while (n.leaf === undefined) {
      const v = f32(x[this.fidx[n.split]]);
      const next = v < f32(n.split_condition) ? n.yes : n.no;
      n = map[next];
    }
    return f32(n.leaf);
  }

  /** logistic-free regression: sum of leaves + base_score in log space. */
  predictLog(x) {
    let s = f32(this.baseScore);
    for (let i = 0; i < this.trees.length; i++) {
      s = f32(s + this._walk(this.trees[i], this.index[i], x));
    }
    return s;
  }

  /** x: [carat,depth,table,x,y,z,cutIdx,colorIdx,clarityIdx] -> USD */
  predictPrice(x) {
    return Math.expm1(this.predictLog(x));
  }

  /** build a feature row from a human-friendly diamond object. */
  row(d) {
    const carat = +d.carat;
    const diameter = 6.0 * Math.cbrt(carat);
    const depth = +d.depth || 61.5;
    const x = +d.x || +diameter.toFixed(2);
    const y = +d.y || +diameter.toFixed(2);
    const z = +d.z || +(diameter * depth / 100).toFixed(2);
    return [carat, depth, +d.table || 57, x, y, z,
      CUT.indexOf(d.cut), COLOR.indexOf(d.color), CLARITY.indexOf(d.clarity)];
  }

  /** 80% interval using the stored log-residual std. */
  valuation(d, residStd) {
    const logp = this.predictLog(this.row(d));
    return {
      price: Math.round(Math.expm1(logp)),
      low: Math.round(Math.expm1(logp - 1.28 * residStd)),
      high: Math.round(Math.expm1(logp + 1.28 * residStd)),
    };
  }

  /**
   * Local explanation: impact of each attribute vs a baseline ("typical") stone.
   * contribution = price(x) - price(x with feature reset to baseline).
   * Honest, model-faithful, and intuitive ("what this attribute adds").
   */
  explain(d, baseline) {
    const x = this.row(d);
    const b = this.row(baseline);
    const full = this.predictPrice(x);
    const out = [];
    const groups = {
      carat: ["carat", "x", "y", "z"], // size travels together
      cut: ["cut"], color: ["color"], clarity: ["clarity"],
      proportions: ["depth", "table"],
    };
    for (const [label, feats] of Object.entries(groups)) {
      const alt = x.slice();
      feats.forEach((f) => (alt[this.fidx[f]] = b[this.fidx[f]]));
      const without = this.predictPrice(alt);
      out.push({ feature: label, impact: full - without });
    }
    out.sort((a, bb) => Math.abs(bb.impact) - Math.abs(a.impact));
    return { price: Math.round(full), contributions: out };
  }
}
