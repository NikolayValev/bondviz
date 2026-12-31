import { TenorLabel, TENOR_LABELS, YieldRow } from "@/lib/types";
import { BC_TO_TENOR } from "@/lib/finance";

export interface PcaResult {
  tenors: TenorLabel[];
  explained: number[];                          // variance ratio per component (top k)
  loadings: number[][];                         // [component][tenorIndex]
  scores: { date: string; values: number[] }[]; // [row].values[component]
}

/** Z-score each column with population std (ddof=0). Zero-variance columns
 *  collapse to zeros. Mirrors (yield_df - mean)/std(ddof=0) in pca_view.py. */
export function standardize(matrix: number[][]): number[][] {
  const nRows = matrix.length;
  if (nRows === 0) return [];
  const nCols = matrix[0].length;
  const out = matrix.map((r) => r.slice());
  for (let c = 0; c < nCols; c++) {
    let mean = 0;
    for (let r = 0; r < nRows; r++) mean += matrix[r][c];
    mean /= nRows;
    let varSum = 0;
    for (let r = 0; r < nRows; r++) varSum += (matrix[r][c] - mean) ** 2;
    const std = Math.sqrt(varSum / nRows); // ddof = 0
    for (let r = 0; r < nRows; r++) out[r][c] = std === 0 ? 0 : (matrix[r][c] - mean) / std;
  }
  return out;
}

/** Sample covariance (1/(N-1)) of the columns. With standardized input this is
 *  the correlation matrix. The 1/(N-1) factor cancels in variance ratios. */
export function covarianceMatrix(data: number[][]): number[][] {
  const nRows = data.length;
  const nCols = nRows > 0 ? data[0].length : 0;
  const cov: number[][] = Array.from({ length: nCols }, () => new Array(nCols).fill(0));
  const denom = Math.max(1, nRows - 1);
  for (let i = 0; i < nCols; i++) {
    for (let j = i; j < nCols; j++) {
      let s = 0;
      for (let r = 0; r < nRows; r++) s += data[r][i] * data[r][j];
      const v = s / denom;
      cov[i][j] = v;
      cov[j][i] = v;
    }
  }
  return cov;
}

/** Jacobi eigensolver for a symmetric matrix. Returns eigenvalues and
 *  eigenvectors (vectors[i] is the i-th eigenvector), sorted by descending
 *  eigenvalue. Each eigenvector's largest-magnitude component is made positive
 *  so the sign is deterministic. */
export function jacobiEigen(input: number[][]): { values: number[]; vectors: number[][] } {
  const n = input.length;
  const a = input.map((r) => r.slice());
  const v: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );

  for (let sweep = 0; sweep < 500; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-18) break;

    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const phi = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]);
        const c = Math.cos(phi);
        const s = Math.sin(phi);
        // A := Jᵀ A J — update off-(p,q) rows/cols symmetrically, then the 2×2 block exactly
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
          a[p][k] = a[k][p];
          a[q][k] = a[k][q];
        }
        const app = a[p][p], aqq = a[q][q], apq = a[p][q];
        a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
        a[p][q] = 0;
        a[q][p] = 0;
        // V := V J
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p];
          const vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }

  const pairs = Array.from({ length: n }, (_, j) => ({
    value: a[j][j],
    vector: v.map((row) => row[j]),
  }));
  pairs.sort((x, y) => y.value - x.value);

  for (const p of pairs) {
    let maxIdx = 0;
    for (let i = 1; i < p.vector.length; i++) {
      if (Math.abs(p.vector[i]) > Math.abs(p.vector[maxIdx])) maxIdx = i;
    }
    if (p.vector[maxIdx] < 0) p.vector = p.vector.map((x) => -x);
  }

  return { values: pairs.map((p) => p.value), vectors: pairs.map((p) => p.vector) };
}

/**
 * What to decompose. "changes" (the usual choice for risk work) takes daily moves in bps and
 * their covariance, so a loading is the move in each tenor on a one-standard-deviation day of
 * that factor. "levels" takes standardized yield levels, as the Python reference does; levels
 * trend, so how much each factor explains depends heavily on the window.
 */
export type PcaBasis = "changes" | "levels";

/** Top-k principal components of Treasury yields, or null with too few usable tenors/rows. */
export function pca(rows: YieldRow[], k: number, basis: PcaBasis = "levels"): PcaResult | null {
  // Tenors numeric in EVERY row, ordered by maturity.
  const tenors: TenorLabel[] = [];
  const bcByTenor = new Map<TenorLabel, string>();
  for (const [bc, label] of Object.entries(BC_TO_TENOR)) bcByTenor.set(label, bc);
  for (const label of TENOR_LABELS) {
    const bc = bcByTenor.get(label);
    if (!bc) continue;
    if (rows.length > 0 && rows.every((r) => typeof r[bc] === "number" && Number.isFinite(r[bc] as number))) {
      tenors.push(label);
    }
  }

  if (tenors.length < 2 || rows.length < 5) return null;

  const levels = rows.map((r) => tenors.map((t) => r[bcByTenor.get(t)!] as number));
  const changes = basis === "changes";
  const data = changes ? demean(dailyChangesBps(levels)) : standardize(levels);
  const dates = rows.slice(changes ? 1 : 0).map((r) => r.date);
  const { values, vectors: raw } = jacobiEigen(covarianceMatrix(data));
  const vectors = changes ? raw.map(orient) : raw;

  const totalVar = values.reduce((a, b) => a + Math.max(0, b), 0) || 1;
  const kk = Math.min(k, values.length);

  const explained = values.slice(0, kk).map((val) => Math.max(0, val) / totalVar);
  const loadings = vectors
    .slice(0, kk)
    .map((vec, c) => (changes ? vec.map((x) => x * Math.sqrt(Math.max(0, values[c]))) : vec));

  // On changes the daily scores are noise around zero; their running total is the factor's path.
  const running = new Array(kk).fill(0);
  const scores = data.map((row, ri) => ({
    date: dates[ri],
    values: vectors.slice(0, kk).map((vec, c) => {
      const score = row.reduce((acc, x, j) => acc + x * vec[j], 0);
      if (!changes) return score;
      running[c] += score;
      return running[c];
    }),
  }));

  return { tenors, explained, loadings, scores };
}

/** Day-over-day moves of each column, percent → bps. */
function dailyChangesBps(levels: number[][]): number[][] {
  return levels.slice(1).map((row, i) => row.map((v, j) => (v - levels[i][j]) * 100));
}

function demean(m: number[][]): number[][] {
  const means = m[0].map((_, j) => m.reduce((a, row) => a + row[j], 0) / m.length);
  return m.map((row) => row.map((v, j) => v - means[j]));
}

/** An eigenvector's sign is arbitrary. Fix it so the charts read the same way every day: a level
 *  factor is positive (yields up), and any other factor is positive at the long end (steeper). */
function orient(vec: number[], k: number): number[] {
  const reference = k === 0 ? vec.reduce((a, b) => a + b, 0) : vec[vec.length - 1] - vec[0] * (k === 1 ? 1 : 0);
  return reference < 0 ? vec.map((x) => -x) : vec;
}
