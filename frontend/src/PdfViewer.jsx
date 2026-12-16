import React, { useEffect, useRef, useState } from "react";
import { getDocument, GlobalWorkerOptions } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";

GlobalWorkerOptions.workerSrc = workerUrl;

export default function PdfViewer({ input, page }) {
  const canvas = useRef(null);
  const [status, setStatus] = useState("");
  useEffect(() => {
    if (!input) return;
    let disposed = false;
    let render;
    setStatus("Loading page…");
    const task = getDocument(typeof input === "string" ? input : { data: input.slice() });
    async function draw() {
      const pdf = await task.promise;
      const sheet = await pdf.getPage(page);
      if (disposed) return;
      const viewport = sheet.getViewport({ scale: 1.3 });
      canvas.current.width = viewport.width;
      canvas.current.height = viewport.height;
      render = sheet.render({ canvasContext: canvas.current.getContext("2d"), viewport });
      await render.promise;
      if (!disposed) setStatus("");
    }
    draw().catch(() => { if (!disposed) setStatus("Unable to display this PDF page."); });
    return () => { disposed = true; render?.cancel(); void task.destroy(); };
  }, [input, page]);
  return <div className="viewer"><span role="status">{status}</span>
    <canvas ref={canvas} aria-label={`PDF page ${page}`}/></div>;
}
