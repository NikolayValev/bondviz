/** Loading placeholder that reserves the space of the content it stands in for, so data arriving
 *  doesn't shift the layout. Size it with height utilities matching the real content. */
export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden="true" className={`animate-pulse rounded-md bg-line/70 ${className}`} />;
}
