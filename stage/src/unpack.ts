import { delta } from "./mlf";

/**
 * Worker: fetches a packed clip (`.mlfz`) and posts it back as a plain `.mlf` file. Unpacking takes
 * a few hundred milliseconds, which would stall the page if it ran beside the drawing.
 */
addEventListener("message", async (event: MessageEvent<string>) => {
  const reply = await fetch(event.data);
  const packed = new Response(reply.body!.pipeThrough(new DecompressionStream("gzip")));
  const file = delta(new Uint8Array(await packed.arrayBuffer()), true).buffer as ArrayBuffer;
  postMessage(file, { transfer: [file] });
});
