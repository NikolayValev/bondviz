import { NextResponse } from "next/server";
import { fetchLatestTreasuryRow } from "@/lib/treasury";

export async function GET() {
  try {
    return NextResponse.json({ row: await fetchLatestTreasuryRow() });
  } catch {
    return NextResponse.json({ row: null }, { status: 503 });
  }
}
