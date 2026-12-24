import { NAMES, TEAM_NAMES, TRICKS_PER_HAND, matchWinner } from "../engine/game";
import type { GameState } from "../engine/game";
import { RESULT_POS, at } from "./layout";
import "./HandResult.css";

// What a scored hand comes to, in a line.
function resultLine(state: GameState): string {
  const r = state.result!;
  const makers = r.alone ? NAMES[r.makerSeat] : TEAM_NAMES[r.makers];
  const plural = !r.alone || r.makerSeat === 0;
  if (r.scoringTeam !== r.makers) {
    return `${makers} ${plural ? "are" : "is"} euchred: ${TEAM_NAMES[r.scoringTeam]} +${r.points}`;
  }
  const take = plural ? "take" : "takes";
  const tricks =
    r.makerTricks === TRICKS_PER_HAND
      ? `all ${TRICKS_PER_HAND}${r.alone ? " alone" : ""}`
      : `${r.makerTricks} tricks`;
  return `${makers} ${take} ${tricks}: +${r.points}`;
}

export default function HandResult({ state }: { state: GameState }) {
  let lines: string[];
  if (state.phase === "thrown-in") lines = ["Everyone passed"];
  else if (state.phase === "hand-over") lines = [resultLine(state)];
  else if (state.phase === "match-over") {
    const winner = matchWinner(state)!;
    const [a, b] = winner === 0 ? state.score : [state.score[1], state.score[0]];
    lines = [resultLine(state), `${TEAM_NAMES[winner]} win ${a}–${b}`];
  } else return null;

  return (
    <div className="hand-result" style={at(RESULT_POS)}>
      <div className="winner-line">{lines[0]}</div>
      {lines[1] && <div className="game-over-line">{lines[1]}</div>}
    </div>
  );
}
