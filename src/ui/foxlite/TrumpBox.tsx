import type { GameState } from "../../engine/game";
import { isRed, makerLine, suitSymbol } from "../shared/labels";
import Card from "./Card";

// Like fox-lite's decree display: the turned-up card while bidding (face down
// in round 2), then the trump suit and who called it.
export default function TrumpBox({ state }: { state: GameState }) {
  if (state.phase === "bid1" || state.phase === "bid2") {
    return (
      <div className="trump">
        <div className="trump__label">Turned up</div>
        <Card card={state.upcard} faceDown={state.phase === "bid2"} small />
      </div>
    );
  }
  if (!state.trump || state.maker === null) return <div className="trump" />;
  return (
    <div className="trump">
      <div className="trump__label">Trump</div>
      <div className={`trump__suit${isRed(state.trump) ? " trump__suit--red" : ""}`}>
        {suitSymbol(state.trump)}
      </div>
      <div className="trump__maker">{makerLine(state.maker, state.alone)}</div>
    </div>
  );
}
