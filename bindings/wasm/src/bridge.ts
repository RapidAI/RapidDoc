export interface OfficeDocument {
  metadata: { format: "office" };
  markdown: string;
  middle_json: unknown;
  content_list_json: unknown;
  diagnostics: string[];
  source_page_count: number;
  assets: Map<string, Uint8Array>;
}
interface Runtime {
  HEAPU8: Uint8Array;
  _rd_reserve(size: number): number;
  _rd_parse(): number;
  _rd_length(): number;
  _rd_release(): void;
}
type Response =
  | { error: { code: string; message: string } }
  | {
      document: Omit<OfficeDocument, "assets" | "metadata">;
      assets: [string, number, number][];
    };

export async function openOffice() {
  const url = new URL("./office.js", import.meta.url);
  const factory = (await import(url.href)).default;
  const runtime: Runtime = await factory();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  return (bytes: Uint8Array): OfficeDocument => {
    try {
      const input = runtime._rd_reserve(bytes.byteLength) >>> 0;
      if (!input)
        throw Object.assign(new Error("Input allocation failed"), {
          code: "resource_limit",
        });
      runtime.HEAPU8.set(bytes, input);
      const start = runtime._rd_parse() >>> 0;
      const length = runtime._rd_length() >>> 0;
      // Parsing can grow memory. Always use the current heap and own exported bytes.
      const heap = runtime.HEAPU8;
      const result: Response = JSON.parse(
        decoder.decode(heap.subarray(start, start + length)),
      );
      if ("error" in result)
        throw Object.assign(new Error(result.error.message), {
          code: result.error.code,
        });
      const assets = new Map<string, Uint8Array>();
      for (const [key, ptr, size] of result.assets) {
        if (ptr + size > heap.length)
          throw new RangeError("Invalid asset range");
        assets.set(key, heap.slice(ptr, ptr + size));
      }
      return { ...result.document, metadata: { format: "office" }, assets };
    } finally {
      runtime._rd_release();
    }
  };
}
