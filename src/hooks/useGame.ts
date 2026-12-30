import { useCallback, useEffect, useRef, useState } from "react";
import {
  HUMAN,
  applyAction,
  collectTrick,
  createGame,
  isLegal,
  nextHand,
} from "../engine/game";
import type { Action, GameState } from "../engine/game";
// The bots' engine. Swap this one import to plug in a different engine.
import { bestMove } from "../engine/search";

const BOT_PHASES = new Set(["bid1", "bid2", "discard", "play"]);

// Every state the bots bring about, until the human is to act, a trick is finished
// (it waits for a click), or the hand is over. While you sit out (your partner went
// alone), tricks aren't held for a click: each stays in sight until the next card is
// led. There's no artificial delay. Some cards take a while because the bots look
// ahead before they play them. The step cap is a runaway-loop backstop.
async function* botMoves(start: GameState): AsyncGenerator<GameState> {
  let s = start;
  for (let step = 0; step < 1000; step++) {
    const held = s.phase === "trick-done" && s.sittingOut === HUMAN;
    if (held) s = collectTrick(s);
    if (!BOT_PHASES.has(s.phase) || s.toAct === HUMAN) {
      if (held) yield s;
      return;
    }
    const next = applyAction(s, await bestMove(s));
    if (next === s) throw new Error(`The bot made an illegal move in ${s.phase}`);
    s = next;
    yield s;
  }
}

export function useGame(): {
  state: GameState;
  busy: boolean;
  failed: boolean; // the bots can't play (the network didn't load)
  act: (action: Action) => void;
  collect: () => void;
  next: () => void;
  newGame: () => void;
} {
  const [state, setState] = useState<GameState>(createGame);
  const [busy, setBusy] = useState(true);
  const [failed, setFailed] = useState(false);
  const stateRef = useRef(state);
  // Bumped by every run: a run that finishes after it was superseded is dropped.
  const generation = useRef(0);

  const set = useCallback((s: GameState) => {
    stateRef.current = s;
    setState(s);
  }, []);

  const run = useCallback(
    async (start: GameState) => {
      const my = ++generation.current;
      set(start);
      setBusy(true);
      try {
        for await (const s of botMoves(start)) {
          if (generation.current !== my) return;
          set(s);
        }
        if (generation.current === my) setBusy(false);
      } catch (error) {
        console.error(error);
        if (generation.current === my) setFailed(true);
      }
    },
    [set],
  );

  // The bots seated before the human bid on the first hand.
  useEffect(() => {
    void run(stateRef.current);
  }, [run]);

  const act = useCallback(
    (action: Action) => {
      const s = stateRef.current;
      if (busy || s.toAct !== HUMAN || !isLegal(s, action)) return;
      void run(applyAction(s, action));
    },
    [busy, run],
  );

  const collect = useCallback(() => {
    const s = stateRef.current;
    if (busy || s.phase !== "trick-done") return;
    void run(collectTrick(s));
  }, [busy, run]);

  const next = useCallback(() => {
    const s = stateRef.current;
    if (busy || (s.phase !== "hand-over" && s.phase !== "thrown-in")) return;
    void run(nextHand(s));
  }, [busy, run]);

  const newGame = useCallback(() => {
    void run(createGame());
  }, [run]);

  return { state, busy, failed, act, collect, next, newGame };
}
