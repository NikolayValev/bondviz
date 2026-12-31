import { describe, it, expect } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { CategoryBarChart } from "@/components/charts/CategoryBarChart";

describe("CategoryBarChart", () => {
  it("draws one bar per (series, category) value", () => {
    const { container, getByRole } = render(
      <CategoryBarChart
        width={600}
        ariaLabel="test bars"
        categories={["2Y", "5Y", "10Y"]}
        series={[
          { id: "carry", label: "Carry", color: "#00d68f", values: [10, 20, 30] },
          { id: "roll", label: "Roll", color: "#5b8def", values: [5, -5, 15] },
        ]}
      />,
    );
    expect(getByRole("img", { name: "test bars" })).toBeTruthy();
    expect(container.querySelectorAll("path.bar").length).toBe(6); // 2 series × 3 categories
  });

  it("marks the net of each stack, and a reference between categories", () => {
    const { container, getByText } = render(
      <CategoryBarChart
        width={600}
        ariaLabel="net"
        net="Net return"
        reference={{ at: 0.5, label: "Duration 3.1" }}
        categories={["2Y", "5Y"]}
        series={[
          { id: "a", label: "Income", color: "red", values: [10, 20] },
          { id: "b", label: "Cost", color: "blue", values: [-4, -30] },
        ]}
      />,
    );
    expect(container.querySelectorAll("circle.net")).toHaveLength(2);
    expect(getByText("Net return")).toBeInTheDocument();
    expect(container.querySelector("g.reference")?.textContent).toBe("Duration 3.1");
  });

  it("writes values on the bars when they fit", () => {
    const texts = (width: number) => {
      const { container, unmount } = render(
        <CategoryBarChart width={width} ariaLabel="v" categories={["2Y", "5Y", "10Y"]} valueLabels={(v) => `=${v}`} series={[{ id: "a", label: "A", color: "red", values: [1, 2, 3] }]} />,
      );
      const out = Array.from(container.querySelectorAll("text")).map((t) => t.textContent).filter((t) => t?.startsWith("="));
      unmount();
      return out;
    };
    expect(texts(600)).toEqual(["=1", "=2", "=3"]);
    expect(texts(180)).toEqual([]);
  });
});

describe("CategoryBarChart readout", () => {
  const chart = (
    <CategoryBarChart
      width={600}
      ariaLabel="carry"
      yUnit=" bps"
      categories={["2Y", "5Y", "10Y"]}
      series={[
        { id: "carry", label: "Carry", color: "#00d68f", values: [119.75, 125, 130.2] },
        { id: "roll", label: "Roll", color: "#5b8def", values: [15, -2, null] },
      ]}
    />
  );

  it("reads each category with a total for stacked bars", () => {
    const { container } = render(chart);
    const svg = container.querySelector("svg[role=img]") as SVGSVGElement;
    const live = container.querySelector("[aria-live]") as HTMLElement;
    fireEvent.keyDown(svg, { key: "ArrowRight" });
    expect(live.textContent).toBe("2Y: Carry 120 bps, Roll 15 bps, total 135 bps");
    fireEvent.keyDown(svg, { key: "End" });
    expect(live.textContent).toBe("10Y: Carry 130 bps"); // a missing value is skipped, no total
    expect(container.querySelector("rect.hover-band")).toBeTruthy();
  });

  it("uses the chart's own formatter when given", () => {
    const { container } = render(
      <CategoryBarChart
        width={600}
        ariaLabel="krd"
        categories={["10Y"]}
        series={[{ id: "k", label: "KRD", color: "red", values: [6.734] }]}
        formatY={(v) => `${v.toFixed(2)} yrs`}
      />,
    );
    fireEvent.keyDown(container.querySelector("svg[role=img]") as SVGSVGElement, { key: "Home" });
    expect(container.querySelector("[aria-live]")?.textContent).toBe("10Y: KRD 6.73 yrs");
  });
});

describe("CategoryBarChart labels", () => {
  const tenors = ["1M", "2M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"];
  const labels = (width: number) => {
    const { container, unmount } = render(
      <CategoryBarChart width={width} ariaLabel="t" categories={tenors} series={[{ id: "s", label: "S", color: "red", values: tenors.map(() => 1) }]} />,
    );
    const out = Array.from(container.querySelectorAll("text")).map((t) => t.textContent).filter((t) => tenors.includes(t ?? ""));
    unmount();
    return out;
  };

  it("labels every category when there's room and thins them out when there isn't", () => {
    expect(labels(900)).toEqual(tenors);
    expect(labels(330)).toEqual(["1M", "3M", "1Y", "3Y", "7Y", "20Y"]);
  });
});

