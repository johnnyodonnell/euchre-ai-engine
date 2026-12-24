import { useState } from "react";
import { HUMAN, SUITS, SUIT_NAMES } from "../../engine/game";
import type { Action, GameState } from "../../engine/game";
import { isRed, suitSymbol } from "../shared/labels";
import "./ActionDock.css";

interface ActionDockProps {
  state: GameState;
  busy: boolean;
  onAct: (action: Action) => void;
  onNext: () => void;
  onNewGame: () => void;
}

// Bottom right of the stage: your bid buttons, or the button that goes on
// after a hand.
export default function ActionDock({ state, busy, onAct, onNext, onNewGame }: ActionDockProps) {
  const [alone, setAlone] = useState(false);
  const stop = (e: React.MouseEvent) => e.stopPropagation();

  if (state.phase === "match-over") {
    return (
      <div className="action-dock" onClick={stop}>
        <button className="btn btn-go" onClick={onNewGame}>
          New game
        </button>
      </div>
    );
  }
  if (state.phase === "hand-over" || state.phase === "thrown-in") {
    return (
      <div className="action-dock" onClick={stop}>
        <button className="btn btn-go" onClick={onNext} disabled={busy}>
          Next hand
        </button>
      </div>
    );
  }

  const bidding = state.phase === "bid1" || state.phase === "bid2";
  if (!bidding || state.toAct !== HUMAN || busy) return null;

  // The Alone choice goes with whichever bid you make next.
  const make = (action: Action) => {
    setAlone(false);
    onAct(action);
  };

  return (
    <div className="action-dock" onClick={stop}>
      <button
        className={`btn-alone ${alone ? "on" : ""}`}
        onClick={() => setAlone(!alone)}
        aria-pressed={alone}
      >
        Alone
      </button>
      <div className="action-buttons">
        <button className="btn btn-pass" onClick={() => make({ type: "pass" })}>
          Pass
        </button>
        {state.phase === "bid1" ? (
          <button className="btn btn-make" onClick={() => make({ type: "order-up", alone })}>
            {state.dealer === HUMAN ? "Pick it up" : "Order up"}
          </button>
        ) : (
          SUITS.filter((s) => s !== state.upcard.suit).map((suit) => (
            <button
              key={suit}
              className={`btn btn-make btn-suit ${isRed(suit) ? "red" : "black"}`}
              onClick={() => make({ type: "call", suit, alone })}
              aria-label={SUIT_NAMES[suit]}
              title={SUIT_NAMES[suit]}
            >
              {suitSymbol(suit)}
            </button>
          ))
        )}
      </div>
    </div>
  );
}
