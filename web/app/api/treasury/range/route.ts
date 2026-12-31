import { NextResponse } from "next/server";
import { fetchTreasuryRange, parseRange } from "@/lib/treasuryYears";

export async function GET(req: Request) {
  const range = parseRange(req.url);
  if (!range) return NextResponse.json({ rows: [] }, { status: 400 });
  try {
    return NextResponse.json(await fetchTreasuryRange(range.start, range.end));
  } catch {
    return NextResponse.json({ rows: [] }, { status: 503 });
  }
}
