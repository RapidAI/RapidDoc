export async function* inspectPages(
  input,
  {
    first = 0,
    last,
    signal,
    onDocument,
    regions,
    webgpu,
    modelBaseUrl,
    onProgress,
  } = {},
) {
  signal?.throwIfAborted();
  const bytes = new Uint8Array(input);
  const worker = new Worker(new URL("./pages.mjs", import.meta.url), {
    type: "module",
  });
  const stop = () => worker.terminate();
  signal?.addEventListener("abort", stop, { once: true });
  try {
    let message = {
      bytes,
      webgpu,
      first,
      last,
      collectDocument: !!onDocument,
      regions,
      base: new URL(modelBaseUrl ?? "../models/", import.meta.url).href,
    };
    for (;;) {
      signal?.throwIfAborted();
      const result = await new Promise((resolve, reject) => {
        const abort = () => reject(signal.reason);
        const finish = (f, v) => {
          signal?.removeEventListener("abort", abort);
          f(v);
        };
        signal?.addEventListener("abort", abort, { once: true });
        worker.onmessage = ({ data }) => {
          if (data.progress) {
            try {
              onProgress?.(data.progress);
            } catch (e) {
              finish(reject, e);
            }
            return;
          }
          if (data.error)
            finish(
              reject,
              Object.assign(Error(data.error), { code: data.code }),
            );
          else finish(resolve, data);
        };
        worker.onerror = worker.onmessageerror = () =>
          finish(reject, Error("PDF Worker failed"));
        worker.postMessage(message, message.bytes ? [bytes.buffer] : []);
      });
      if (result.done) {
        signal?.throwIfAborted();
        if (onDocument) onDocument(result.document);
        return;
      }
      yield result.page;
      message = { next: true };
    }
  } finally {
    signal?.removeEventListener("abort", stop);
    stop();
  }
}
