import { ImageResponse } from "next/og";
import { BRAND_HEX as C } from "@/lib/brand";
import { AUTHOR, OG_IMAGE, SITE_NAME, SITE_TAGLINE, SITE_URL } from "@/lib/site";

// Social preview card (also used for X via summary_large_image). Static: no data fetch, so it
// renders once at build. The two curves are illustrative shapes with no numbers on them.

export const alt = OG_IMAGE.alt;
export const size = { width: OG_IMAGE.width, height: OG_IMAGE.height };
export const contentType = "image/png";

const W = 1056;
const H = 250;
const TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30];
const NOW = [4.46, 4.5, 4.6, 4.83, 4.84, 4.87, 4.95, 5.06, 5.5, 5.47];
const YEAR_AGO = [3.65, 3.62, 3.55, 3.5, 3.56, 3.72, 3.92, 4.14, 4.76, 4.82];

function path(yields: number[]): string {
  const x = (t: number) => (Math.sqrt(t) / Math.sqrt(30)) * (W - 8) + 4;
  const y = (v: number) => H - 12 - ((v - 3.4) / (5.6 - 3.4)) * (H - 24);
  return TENORS.map((t, i) => `${i === 0 ? "M" : "L"}${x(t).toFixed(1)},${y(yields[i]).toFixed(1)}`).join(" ");
}

export default function OpengraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "60px 72px",
          background: C.bg,
          color: C.text,
          fontFamily: "sans-serif",
        }}
      >
        <div style={{ display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", fontSize: 76, fontWeight: 700, letterSpacing: -2 }}>{SITE_NAME}</div>
          <div style={{ display: "flex", fontSize: 38, lineHeight: 1.3, color: C.muted, marginTop: 12 }}>{SITE_TAGLINE}</div>
        </div>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
          {[0, 1, 2, 3].map((i) => (
            <line key={i} x1={0} x2={W} y1={12 + i * ((H - 24) / 3)} y2={12 + i * ((H - 24) / 3)} stroke={C.line} strokeWidth={2} />
          ))}
          <path d={path(YEAR_AGO)} fill="none" stroke={C.seriesRef} strokeWidth={5} />
          <path d={path(NOW)} fill="none" stroke={C.accent} strokeWidth={7} />
        </svg>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 26, color: C.muted }}>
          <span>{SITE_URL.replace("https://", "")}</span>
          <span>{AUTHOR.name}</span>
        </div>
      </div>
    ),
    size,
  );
}
