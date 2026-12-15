// A web worker that runs Stardust in the browser, for sites without a server.
// The engine code is small and answers rule questions at once; the network
// streams in alongside and the thinking questions wait for it.
const code = (async () => {
  const imports = { env: { now: () => performance.now() } };
  // Streaming compiles while downloading, but needs the wasm content type.
  const { instance } = await WebAssembly.instantiateStreaming(fetch('/stardust.wasm'), imports)
    .catch(async () => WebAssembly.instantiate(await (await fetch('/stardust.wasm')).arrayBuffer(), imports));
  return instance.exports;
})();
const net = fetch('/stardust.nnue.gz').then(r => {
  if (!r.ok) throw new Error('could not download the network');
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
});
const engine = (async () => {
  const [e, bytes] = await Promise.all([code, net]);
  write(e, new Uint8Array(bytes));
  if (!e.load_net()) throw new Error(read(e));
  return e;
})();
// Unhandled until a thinking question asks for it.
engine.catch(() => {});

// Any call can grow the memory, which replaces its buffer.
function write(e, bytes) {
  const at = e.reserve(bytes.length);
  new Uint8Array(e.memory.buffer, at, bytes.length).set(bytes);
}
const read = e => new TextDecoder().decode(new Uint8Array(e.memory.buffer, e.answer_ptr(), e.answer_len()));

onmessage = async ({ data: { id, question, body } }) => {
  try {
    const e = await (question === 'state' ? code : engine);
    write(e, new TextEncoder().encode(`${question}\n${body}`));
    const ok = !!e.ask();
    postMessage({ id, ok, text: read(e) });
  } catch (err) {
    postMessage({ id, ok: false, text: JSON.stringify({ error: err.message }) });
  }
};
