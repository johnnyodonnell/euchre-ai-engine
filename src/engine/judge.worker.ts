// Runs the network for search.ts. The first message has the program and the network's
// file. Every other message is positions, and the answer is the network's scores.

import { MOVES, POSITION_BYTES } from "./encode";

// What training/euchre_web/src/lib.rs offers for the network.
interface Judge {
  memory: WebAssembly.Memory;
  room(length: number): number;
  load(): void;
  judge(): number;
}

let program: Judge;

function write(bytes: Uint8Array): void {
  const at = program.room(bytes.length);
  new Uint8Array(program.memory.buffer, at, bytes.length).set(bytes);
}

type Start = { module: WebAssembly.Module; network: ArrayBuffer };

self.onmessage = ({ data }: MessageEvent<Start | Uint8Array>) => {
  if (data instanceof Uint8Array) {
    write(data);
    const at = program.judge();
    const count = (data.length / POSITION_BYTES) * MOVES;
    self.postMessage(new Float32Array(program.memory.buffer, at, count).slice());
  } else {
    program = new WebAssembly.Instance(data.module).exports as unknown as Judge;
    write(new Uint8Array(data.network));
    program.load();
  }
};
