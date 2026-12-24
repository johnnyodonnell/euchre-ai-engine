import { HUMAN } from "../../engine/game";
import type { Card as CardType } from "../../engine/game";
import { playableIds } from "../shared/labels";
import type { TableProps } from "../shared/types";
import BotSeat from "./BotSeat";
import SeatMeta from "./SeatMeta";
import Hand from "./Hand";
import TableBox from "./TableBox";
import TrumpBox from "./TrumpBox";
import Score from "./Score";
import BidBar from "./BidBar";
import Banner from "./Banner";
import "./app.css";

// The fox-lite style table: fox-lite-ai-engine's light look, laid out for four
// seats on a three-by-three grid.
export default function Table({
  state,
  busy,
  onAct,
  onCollect,
  onNext,
  onNewGame,
  faceUp,
  onToggleFaceUp,
}: TableProps) {
  const playable = playableIds(state, busy);
  // Your turn to bid, discard or play.
  const yourTurn = !busy && state.toAct === HUMAN;
  const pick = (card: CardType) =>
    onAct(state.phase === "discard" ? { type: "discard", card } : { type: "play", card });

  // Bid pills show only while bidding: once trump is made, the trump box says
  // who made it.
  const bidding = state.phase === "bid1" || state.phase === "bid2";
  const bidOf = (seat: number) => (bidding ? state.bids[seat] : null);

  const bot = (seat: number, side: "top" | "left" | "right") => (
    <BotSeat
      seat={seat}
      cards={state.hands[seat]}
      bid={bidOf(seat)}
      isDealer={state.dealer === seat}
      sittingOut={state.sittingOut === seat}
      faceUp={faceUp}
      side={side}
    />
  );
  const waiting = state.phase === "trick-done";

  return (
    // A finished trick stays on the table until you click anywhere.
    <main className={waiting ? "page page--waiting-click" : "page"} onClick={onCollect}>
      <button
        className={faceUp ? "show-cards show-cards--on" : "show-cards"}
        onClick={(e) => {
          e.stopPropagation();
          onToggleFaceUp();
        }}
      >
        Show cards
      </button>

      <div className="layout">
        <div className="area-trump">
          <TrumpBox state={state} />
        </div>
        <div className="area-partner">{bot(2, "top")}</div>
        <div className="area-score">
          <Score score={state.score} tricksWon={state.tricksWon} />
        </div>

        <div className="area-left">{bot(1, "left")}</div>
        <div className="area-table">
          <TableBox trick={state.trick} trickWinner={state.trickWinner} dealer={state.dealer} />
        </div>
        <div className="area-right">{bot(3, "right")}</div>

        <div className={`area-you seat${state.sittingOut === HUMAN ? " seat--out" : ""}`}>
          <Hand cards={state.hands[HUMAN]} locked={!yourTurn} playable={playable} onPick={pick} />
          <SeatMeta
            seat={HUMAN}
            bid={bidOf(HUMAN)}
            isDealer={state.dealer === HUMAN}
            sittingOut={state.sittingOut === HUMAN}
          />
          <BidBar state={state} busy={busy} onAct={onAct} />
        </div>
      </div>

      <Banner state={state} busy={busy} onNext={onNext} onNewGame={onNewGame} />
    </main>
  );
}
