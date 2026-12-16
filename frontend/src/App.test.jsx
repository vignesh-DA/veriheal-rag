// @vitest-environment jsdom
import React from "react";
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";
import records from "./demo.json";
import PdfViewer from "./PdfViewer";

const pdf = vi.hoisted(() => ({ load: vi.fn() }));
vi.mock("pdfjs-dist", () => ({ getDocument: pdf.load, GlobalWorkerOptions: {} }));
// Replace graph layout in jsdom; preserve the graph builder's actual nodes,
// edges and click handler so the test exercises the recorded relationships.
vi.mock("@xyflow/react", () => ({
  Background: () => null, Controls: () => null, Position: { Left: "left", Right: "right" },
  ReactFlow: ({ nodes, edges, onNodeClick }) => <div>
    {nodes.map(node => <button key={node.id} onClick={event => onNodeClick(event, node)}>{node.data.label}</button>)}
    {edges.map(edge => <span key={edge.id} data-testid="edge">{edge.source}/{edge.target}</span>)}
  </div>,
}));

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

test("shows the frozen claim paths and switches the quoted passage", () => {
  render(<App />);
  const record = records[0];
  expect(screen.getAllByTestId("edge").map(e => e.textContent)).toEqual(
    record.claims.flatMap((c, i) => c.sources.map(id => "claim-" + i + "/" + id)));
  for (const source of record.sources) {
    fireEvent.click(screen.getByRole("button", { name: "Evidence · p. " + source.pages.join(", ") }));
    expect(screen.getByRole("blockquote").textContent).toBe(source.text);
  }
  fireEvent.click(screen.getByRole("button", { name: "Replay record" }));
  expect(screen.getByRole("link", { name: "Download frozen Table 3" }).hasAttribute("download")).toBe(true);
});

test("renders the selected PDF page and reports a load failure", async () => {
  const errors = vi.spyOn(console, "error");
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({});
  const getPage = vi.fn(async () => ({
    getViewport: () => ({width: 120, height: 200}),
    render: () => ({promise: Promise.resolve(), cancel: vi.fn()}),
  }));
  const destroy = vi.fn();
  pdf.load.mockImplementation(() => ({ promise: Promise.resolve({getPage}), destroy }));
  const view = render(<PdfViewer input="local.pdf" page={1} />);
  await waitFor(() => expect(screen.getByRole("status").textContent).toBe(""));
  view.rerender(<PdfViewer input="local.pdf" page={2} />);
  await waitFor(() => expect(getPage).toHaveBeenCalledWith(2));
  expect(destroy).toHaveBeenCalled();
  pdf.load.mockImplementationOnce(() => ({ promise: Promise.reject(Error("invalid PDF")), destroy }));
  view.rerender(<PdfViewer input="invalid.pdf" page={1} />);
  await screen.findByText("Unable to display this PDF page.");
  expect(errors).not.toHaveBeenCalled();
});
