// The AI engine: a neural network that learned Euchre by playing itself (see
// training/). It runs in the browser, in about a millisecond a move.
//
// Contract, the same as random.ts:
//   bestMove(state) -> an Action for state.toAct
// It rejects if the network can't load. The bots never fall back to random moves.

import * as ort from "onnxruntime-web/wasm";
import { INPUTS, encode, moveNumber } from "./encode";
import { legalActions } from "./game";
import type { Action, GameState } from "./game";

// One thread is plenty, and more would need special headers from the server.
ort.env.wasm.numThreads = 1;

// Loaded once, as soon as the app starts. Failing to load is reported by
// bestMove, so it isn't an unhandled error here.
const session = ort.InferenceSession.create(`${import.meta.env.BASE_URL}models/current.onnx`);
session.catch(() => {});

export async function bestMove(state: GameState): Promise<Action> {
  const network = await session;
  const input = new ort.Tensor("float32", encode(state), [1, INPUTS]);
  const scores = (await network.run({ input })).policy.data as Float32Array;
  const score = (a: Action): number => scores[moveNumber(state, a)];
  return legalActions(state).reduce((best, a) => (score(a) > score(best) ? a : best));
}
