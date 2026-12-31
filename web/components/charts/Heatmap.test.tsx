import { describe, it, expect } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { Heatmap, dateTickIndices } from "@/components/charts/Heatmap";

describe("Heatmap", () => {
  it("renders one cell per (date, tenor) when given explicit dimensions", () => {
    const { container } = render(
      <Heatmap
        ariaLabel="test heatmap"
        width={300}
        height={120}
        dates={["2025-01-02", "2025-01-03"]}
        tenors={["3M", "2Y", "10Y"]}
        values={[
          [5.0, 4.0, 4.5],
          [5.1, 4.1, 4.6],
        ]}
      />,
    );
    expect(container.querySelectorAll("rect.heatmap-cell")).toHaveLength(6);
    expect(container.querySelector("svg[role=img]")?.getAttribute("aria-label")).toBe("test heatmap");
  });

  it("renders all-null rows as grid-colored cells without crashing", () => {
    const { container } = render(
      <Heatmap
        ariaLabel="null heatmap"
        width={200}
        height={100}
        dates={["2025-01-02"]}
        tenors={["3M", "2Y"]}
        values={[[null, null]]}
      />,
    );
    const cells = container.querySelectorAll("rect.heatmap-cell");
    expect(cells).toHaveLength(2);
    cells.forEach((c) => expect(c.getAttribute("fill")).toBe("var(--grid)"));
  });

  it("renders all-equal values without dividing by zero", () => {
    const { container } = render(
      <Heatmap
        ariaLabel="flat heatmap"
        width={200}
        height={100}
        dates={["2025-01-02", "2025-01-03"]}
        tenors={["3M", "2Y"]}
        values={[
          [4, 4],
          [4, 4],
        ]}
      />,
    );
    const cells = container.querySelectorAll("rect.heatmap-cell");
    expect(cells).toHaveLength(4);
    const fills = new Set(Array.from(cells).map((c) => c.getAttribute("fill")));
    expect(fills.size).toBe(1); // all the same color
  });

  it("handles a single date × single tenor", () => {
    const { container } = render(
      <Heatmap
        ariaLabel="single cell heatmap"
        width={120}
        height={80}
        dates={["2025-01-02"]}
        tenors={["10Y"]}
        values={[[4.5]]}
      />,
    );
    expect(container.querySelectorAll("rect.heatmap-cell")).toHaveLength(1);
  });
});

describe("dateTickIndices", () => {
  it("always includes the first and last column", () => {
    const ticks = dateTickIndices(104, 700);
    expect(ticks[0]).toBe(0);
    expect(ticks.at(-1)).toBe(103);
    expect(ticks).toHaveLength(8);
  });
  it("labels fewer dates on a phone and never repeats one", () => {
    expect(dateTickIndices(104, 200)).toEqual([0, 103]);
    expect(dateTickIndices(3, 700)).toEqual([0, 1, 2]);
    expect(dateTickIndices(1, 700)).toEqual([0]);
    expect(dateTickIndices(0, 700)).toEqual([]);
  });
});

describe("Heatmap axes", () => {
  it("draws a date axis and a min→max color legend with units", () => {
    const dates = Array.from({ length: 40 }, (_, i) => new Date(Date.UTC(2025, 0, 2 + i * 7)).toISOString().slice(0, 10));
    const { container } = render(
      <Heatmap
        ariaLabel="axes heatmap"
        width={400}
        height={300}
        dates={dates}
        tenors={["3M", "10Y"]}
        values={dates.map((_, i) => [4 + i / 100, 4.5 - i / 100])}
        unit="%"
      />,
    );
    const dateLabels = Array.from(container.querySelectorAll("text.heatmap-date")).map((t) => t.textContent);
    expect(dateLabels.length).toBeGreaterThanOrEqual(2);
    expect(dateLabels[0]).toMatch(/Jan.*25/);
    const legend = container.querySelector("g.heatmap-legend");
    expect(legend?.textContent).toContain("4.00%");
    expect(legend?.textContent).toContain("4.50%");
  });
});

describe("Heatmap readout", () => {
  const props = {
    ariaLabel: "yields",
    width: 500,
    height: 300,
    unit: "%",
    dates: ["2026-10-12", "2026-10-13", "2026-10-14"],
    tenors: ["2Y", "10Y"],
    values: [
      [4.7, 5.1],
      [4.75, 5.15],
      [4.8, null],
    ],
  };

  it("walks dates and tenors by keyboard, starting at the latest date", () => {
    const { container } = render(<Heatmap {...props} />);
    const svg = container.querySelector("svg[role=img]") as SVGSVGElement;
    const live = container.querySelector("[aria-live]") as HTMLElement;
    fireEvent.keyDown(svg, { key: "ArrowRight" });
    expect(live.textContent).toBe("Oct 14, 2026, 2Y: 4.80%");
    fireEvent.keyDown(svg, { key: "ArrowUp" });
    expect(live.textContent).toBe("Oct 14, 2026, 10Y: no data");
    fireEvent.keyDown(svg, { key: "ArrowLeft" });
    expect(live.textContent).toBe("Oct 13, 2026, 10Y: 5.15%");
    fireEvent.keyDown(svg, { key: "Home" });
    expect(live.textContent).toBe("Oct 12, 2026, 10Y: 5.10%");
    expect(container.querySelector("rect.heatmap-focus")).toBeTruthy();
    fireEvent.keyDown(svg, { key: "Escape" });
    expect(container.querySelector("rect.heatmap-focus")).toBeNull();
  });

  it("reads the cell under the pointer without announcing it", () => {
    const { container } = render(<Heatmap {...props} />);
    const svg = container.querySelector("svg[role=img]") as SVGSVGElement;
    // Plot is 40px in and 30px down; cells are (500 − 40 − 8) / 3 ≈ 151 wide and (300 − 30 − 28) / 2
    // = 121 tall, with the longest maturity on top.
    fireEvent.pointerMove(svg, { clientX: 40 + 151 + 10, clientY: 30 + 10 });
    const box = container.querySelector("div[aria-hidden='true'].absolute") as HTMLElement;
    expect(box.textContent).toBe("Oct 13, 202610Y5.15%");
    expect(container.querySelector("[aria-live]")?.textContent).toBe("");
  });
});

