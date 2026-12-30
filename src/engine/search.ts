// The AI engine: the network from training/, looking ahead before it plays a card.
// In tricks 2 to 4 it guesses the cards it can't see, plays every card it could play
// out on each guess, and takes the best one (training/euchre_core/src/search.rs).
//
// Contract, the same as neural.ts and random.ts:
//   bestMove(state) -> an Action for state.toAct
// It rejects if the network can't load. The bots never fall back to random moves.
//
// The search and the network are Rust, compiled to search.wasm by training/build_web.sh.
// Nearly all of the time goes to the network, so that runs in workers, on a few of the
// computer's cores (judge.worker.ts). The search itself takes a few hundredths of a
// second, so it runs here.

import { MOVES, POSITION_BYTES, knownHand, moveNumber } from "./encode";
import { HUMAN, legalActions } from "./game";
import type { Action, GameState } from "./game";
import fastProgram from "./search-fast.wasm?url";
import program from "./search.wasm?url";

// How many deals to try before a card, and the longest that may take (ms).
const DEALS = 1000;
const TIME_LIMIT = 2000;
// The seats where a person plays, a bit for each. The search expects them to make
// other moves than the network would more often.
const PEOPLE = 1 << HUMAN;
// How many workers run the network, and how many positions each gets at a time.
const JUDGES = Math.max(1, Math.min(4, navigator.hardwareConcurrency - 1));
const AT_ONCE = 64;

// What training/euchre_web/src/lib.rs offers for the search.
interface Search {
  memory: WebAssembly.Memory;
  room(length: number): number;
  start(deals: number, people: number, seed: number): void;
  waiting(): number;
  positions(): number;
  scores(): number;
  answer(): void;
  stop(): void;
  best(): number;
}

// Loaded once, as soon as the app starts. If that fails, bestMove says so.
const ready = load();
ready.catch(() => {});

async function load(): Promise<{ search: Search; judges: Worker[] }> {
  const [module, network] = await Promise.all([
    // The fast one uses an instruction that not every browser has.
    WebAssembly.compileStreaming(fetch(fastProgram)).catch(() =>
      WebAssembly.compileStreaming(fetch(program)),
    ),
    fetch(`${import.meta.env.BASE_URL}models/current.onnx`).then((file) => file.arrayBuffer()),
  ]);
  const judges = Array.from({ length: JUDGES }, () => {
    const judge = new Worker(new URL("./judge.worker.ts", import.meta.url), { type: "module" });
    judge.postMessage({ module, network });
    return judge;
  });
  const { exports } = await WebAssembly.instantiate(module);
  return { search: exports as unknown as Search, judges };
}

function ask(judge: Worker, positions: Uint8Array): Promise<Float32Array> {
  return new Promise((resolve, reject) => {
    judge.onmessage = ({ data }: MessageEvent<Float32Array>) => resolve(data);
    judge.onerror = ({ message }) => reject(new Error(message));
    judge.postMessage(positions);
  });
}

// Get the network's scores for all the waiting positions. A worker that's done with
// some takes the next ones.
async function judgeAll(search: Search, judges: Worker[]): Promise<void> {
  const waiting = search.waiting();
  const share = Math.min(AT_ONCE, Math.ceil(waiting / judges.length));
  const scoresAt = search.scores(); // this can move the memory, so it goes first
  const scores = new Float32Array(search.memory.buffer, scoresAt, waiting * MOVES);
  const positions = new Uint8Array(
    search.memory.buffer,
    search.positions(),
    waiting * POSITION_BYTES,
  );
  let next = 0;
  await Promise.all(
    judges.map(async (judge) => {
      while (next < waiting) {
        const from = next;
        next += share;
        const some = positions.slice(from * POSITION_BYTES, next * POSITION_BYTES);
        scores.set(await ask(judge, some), from * MOVES);
      }
    }),
  );
}

async function think(hand: Uint8Array): Promise<number> {
  const { search, judges } = await ready;
  const deadline = performance.now() + TIME_LIMIT;
  const at = search.room(hand.length);
  new Uint8Array(search.memory.buffer, at, hand.length).set(hand);
  search.start(DEALS, PEOPLE, Math.random() * 2 ** 32);
  while (search.waiting() > 0) {
    await judgeAll(search, judges);
    search.answer();
    if (performance.now() > deadline) search.stop();
  }
  return search.best();
}

let last: Promise<unknown> = Promise.resolve();

export async function bestMove(state: GameState): Promise<Action> {
  const actions = legalActions(state);
  if (actions.length === 1) return actions[0];
  // One question at a time. The search only gets to see what this bot can know.
  const answer = last.then(() => think(knownHand(state)));
  last = answer.catch(() => {});
  const move = await answer;
  return actions.find((a) => moveNumber(state, a) === move)!;
}
