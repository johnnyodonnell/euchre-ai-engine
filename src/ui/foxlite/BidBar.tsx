import { useState } from "react";
import { HUMAN, SUITS, SUIT_NAMES } from "../../engine/game";
import type { Action, GameState } from "../../engine/game";
import { isRed, suitSymbol } from "../shared/labels";

interface BidBarProps {
  state: GameState;
  busy: boolean;
  onAct: (action: Action) => void;
}

// Your bid buttons, under your hand: Pass, Order up (Pick it up for the
// dealer) or the three other suits in round 2, and an Alone toggle that goes
// with whichever bid you make. The row keeps its height when empty.
export default function BidBar({ state, busy, onAct }: BidBarProps) {
  const [alone, setAlone] = useState(false);
  const bidding = state.phase === "bid1" || state.phase === "bid2";
  if (!bidding || state.toAct !== HUMAN || busy) return <div className="bids" />;

  const make = (action: Action) => {
    setAlone(false);
    onAct(action);
  };

  return (
    <div className="bids">
      <button className="btn btn--secondary" onClick={() => make({ type: "pass" })}>
        Pass
      </button>
      {state.phase === "bid1" ? (
        <button className="btn" onClick={() => make({ type: "order-up", alone })}>
          {state.dealer === HUMAN ? "Pick it up" : "Order up"}
        </button>
      ) : (
        SUITS.filter((s) => s !== state.upcard.suit).map((suit) => (
          <button
            key={suit}
            className={`btn btn--secondary btn--suit${isRed(suit) ? " btn--suit-red" : ""}`}
            onClick={() => make({ type: "call", suit, alone })}
            aria-label={SUIT_NAMES[suit]}
            title={SUIT_NAMES[suit]}
          >
            {suitSymbol(suit)}
          </button>
        ))
      )}
      <button
        className={`btn btn--secondary btn-alone${alone ? " btn--on" : ""}`}
        onClick={() => setAlone(!alone)}
        aria-pressed={alone}
      >
        Alone
      </button>
    </div>
  );
}
