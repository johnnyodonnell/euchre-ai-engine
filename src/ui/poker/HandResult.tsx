import type { GameState } from "../../engine/game";
import { gameOverLine, resultLine } from "../shared/labels";
import { RESULT_POS, at } from "./layout";
import "./HandResult.css";

export default function HandResult({ state }: { state: GameState }) {
  let lines: string[];
  if (state.phase === "thrown-in") lines = ["Everyone passed"];
  else if (state.phase === "hand-over") lines = [resultLine(state)];
  else if (state.phase === "match-over") lines = [resultLine(state), gameOverLine(state)!];
  else return null;

  return (
    <div className="hand-result" style={at(RESULT_POS)}>
      <div className="winner-line">{lines[0]}</div>
      {lines[1] && <div className="game-over-line">{lines[1]}</div>}
    </div>
  );
}
