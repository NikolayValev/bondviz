import { NextResponse } from "next/server";
import { toSpreadPoints } from "@/lib/signal";
import { fetchTreasuryRange, parseRange } from "@/lib/treasuryYears";

export async function GET(req: Request) {
  const range = parseRange(req.url);
  if (!range) return NextResponse.json({ points: [] }, { status: 400 });
  try {
    const { rows, missingYears } = await fetchTreasuryRange(range.start, range.end);
    return NextResponse.json({ points: toSpreadPoints(rows), missingYears });
  } catch {
    return NextResponse.json({ points: [] }, { status: 503 });
  }
}
