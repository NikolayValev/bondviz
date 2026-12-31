import { bondAnalytics } from "@/lib/finance";
import { interp } from "@/lib/interp";

export interface CarryPoint {
  label: string;
  years: number;
  yieldPct: number; // y(T) in percent
  carryBps: number; // running-yield income over the horizon, in bps of price
  rollBps: number; // roll-down return over the horizon, in bps
  financingBps: number; // repo interest over the horizon, in bps (0 when unfunded)
  totalBps: number; // carryBps + rollBps − financingBps
  breakevenBps: number; // yield sell-off (bps) that zeroes the horizon return
  breakevenRepoPct: number; // repo rate (ACT/360, percent) at which carry + roll nets to zero
  totalPct: number; // total horizon return, percent
}

export interface CurveInput {
  years: number;
  yieldPct: number;
  label: string;
}

/** Repo interest accrues on actual days over a 360-day year. */
const ACT_360 = 365 / 360;

/**
 * Carry & roll-down per tenor over a holding horizon, assuming a STATIC curve.
 *   carry     = y(T)·h                      (running-yield income over horizon)
 *   roll      = Dur(T−h)·(y(T) − y(T−h))    (price gain as the bond ages down the curve)
 *   financing = repo·h·365/360              (borrowing the full price in repo; 0 if unfunded)
 * Dur is the modified duration of a par bond at maturity T−h (semiannual, like the quotes).
 * Breakeven = total / Dur = bps yields can rise over the horizon before return = 0; the
 * breakeven repo rate is the borrowing cost that would do the same.
 * Tenors with maturity ≤ horizon are excluded (a bond shorter than the horizon
 * cannot roll for the full period).
 */
export function carryRollDown(curve: CurveInput[], horizonYears: number, repoPct = 0): CarryPoint[] {
  const clean = curve
    .filter((p) => Number.isFinite(p.years) && Number.isFinite(p.yieldPct))
    .sort((a, b) => a.years - b.years);
  if (clean.length === 0) return [];

  const xs = clean.map((p) => p.years);
  const ys = clean.map((p) => p.yieldPct);
  const h = horizonYears;
  const eps = 1e-9;
  const financing = (repoPct / 100) * h * ACT_360;
  const out: CarryPoint[] = [];

  for (const p of clean) {
    if (p.years <= h + eps) continue;
    const rollMat = p.years - h;
    // A tenor whose rolled maturity falls below the curve's shortest point has no
    // curve data to roll down to (flat-extrapolation would yield zero roll), so
    // exclude it rather than report a degenerate zero roll-down.
    if (rollMat < xs[0]) continue;
    const yT = p.yieldPct / 100;
    const yRoll = interp(rollMat, xs, ys) / 100;

    // Modified duration of the rolled bond, priced as a par bond at its own yield.
    const dur = bondAnalytics({
      face: 100, coupon: yRoll, yield_: yRoll, years: rollMat, freq: 2, convention: "street",
    }).duration;

    const carry = yT * h;
    const roll = dur * (yT - yRoll);
    const total = carry + roll - financing;
    const breakeven = dur > eps ? total / dur : 0;

    out.push({
      label: p.label,
      years: p.years,
      yieldPct: p.yieldPct,
      carryBps: carry * 10_000,
      rollBps: roll * 10_000,
      financingBps: financing * 10_000,
      totalBps: total * 10_000,
      breakevenBps: breakeven * 10_000,
      breakevenRepoPct: h > 0 ? ((carry + roll) / (h * ACT_360)) * 100 : 0,
      totalPct: total * 100,
    });
  }
  return out;
}
