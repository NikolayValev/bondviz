"use client";

import dynamic from "next/dynamic";
import { PageHeader } from "@/components/ui/PageHeader";
import { Skeleton } from "@/components/ui/Skeleton";

const Panel = dynamic(() => import("./PanelMount"), {
  ssr: false,
  loading: () => (
    <div role="status" aria-label="Loading the assistant" className="grid grid-cols-1 gap-4 lg:grid-cols-[24rem_minmax(0,1fr)]">
      <Skeleton className="h-[65svh] lg:h-[36rem]" />
      <Skeleton className="h-64 lg:h-[36rem]" />
    </div>
  ),
});

export function CommandPanelClient() {
  return (
    <div className="space-y-10">
      <PageHeader title="Chart assistant" method="assistant">
        Describe a chart and a language model builds it from this site’s live Treasury data. Pin the ones you want to keep; they stay in this browser.
      </PageHeader>
      {/* A set height on desktop, so the chat and the dashboard scroll on their own. */}
      <div className="lg:h-[36rem]">
        <Panel />
      </div>
    </div>
  );
}
