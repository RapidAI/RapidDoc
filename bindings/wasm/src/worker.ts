import { openOffice } from "./bridge.js";

import { openOcr } from "./ocr-engine.js";
let ocr: ReturnType<typeof openOcr> | undefined;
let parse: ReturnType<typeof openOffice> | undefined;
const worker = self as unknown as {
  postMessage(message: unknown, transfer?: Transferable[]): void;
};
self.onmessage = async (
  event: MessageEvent<{ id: number; input: File | Uint8Array; base: string; webgpu?: string }>,
) => {
  const { id, input, base } = event.data;
  try {
    const bytes =
      input instanceof Uint8Array
        ? input
        : new Uint8Array(await input.arrayBuffer());
    const image =
      (bytes[0] === 137 &&
        bytes[1] === 80 &&
        bytes[2] === 78 &&
        bytes[3] === 71) ||
      (bytes[0] === 255 && bytes[1] === 216);
    const doc = image
      ? await (
          await (ocr ??= openOcr(true, event.data.webgpu))
        )(bytes, base, (progress) => worker.postMessage({ id, progress }))
      : (await (parse ??= openOffice()))(bytes);
    worker.postMessage(
      { id, doc },
      [...doc.assets.values()].map((value) => value.buffer as ArrayBuffer),
    );
  } catch (cause) {
    const error = cause as { message?: string; code?: unknown };
    const fatal = typeof error?.code !== "string";
    worker.postMessage({
      id,
      error: {
        code: fatal ? "runtime_error" : error.code,
        message: error?.message ?? String(cause),
      },
      fatal,
    });
  }
};
