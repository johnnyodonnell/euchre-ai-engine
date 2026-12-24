import { useEffect, useState } from "react";
import { HUMAN, SEATS } from "../../engine/game";
import type { Card as CardType } from "../../engine/game";
import { playableIds } from "../shared/labels";
import type { TableProps } from "../shared/types";
// The page styles first (reset, dark room, fonts), then the table's.
import "./page.css";
import Felt from "./Felt";
import Seat from "./Seat";
import Hand from "./Hand";
import Center from "./Center";
import DealerButton from "./DealerButton";
import { ScorePanel, TrumpPanel } from "./SidePanels";
import ActionDock from "./ActionDock";
import HandResult from "./HandResult";
import ShowCards from "./ShowCards";
import { STAGE_HEIGHT, STAGE_WIDTH } from "./layout";
import "./Table.css";

// Scale the fixed-size stage to fit the window, preserving its aspect ratio.
function useStageScale(): number {
  const compute = () => Math.min(window.innerWidth / STAGE_WIDTH, window.innerHeight / STAGE_HEIGHT);
  const [scale, setScale] = useState(compute);
  useEffect(() => {
    const onResize = () => setScale(compute());
    onResize();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return scale;
}

// The poker apps' felt table: a fixed-size stage scaled to fit the window.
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
  const scale = useStageScale();

  const playable = playableIds(state, busy);
  const pick = (card: CardType) =>
    onAct(state.phase === "discard" ? { type: "discard", card } : { type: "play", card });

  const bidding = state.phase === "bid1" || state.phase === "bid2";

  return (
    // A finished trick stays on the table until you click anywhere.
    <div className={`viewport ${state.phase === "trick-done" ? "waiting-click" : ""}`} onClick={onCollect}>
      <ShowCards enabled={faceUp} onToggle={onToggleFaceUp} />

      <div
        className="stage"
        style={{ width: STAGE_WIDTH, height: STAGE_HEIGHT, transform: `scale(${scale})` }}
      >
        <Felt />
        <TrumpPanel trump={state.trump} maker={state.maker} alone={state.alone} />
        <ScorePanel score={state.score} tricks={state.tricksWon} />

        <Center
          upcard={bidding ? state.upcard : null}
          upcardFaceDown={state.phase === "bid2"}
          trick={state.trick}
          trickWinner={state.trickWinner}
        />

        <DealerButton seat={state.dealer} />

        {Array.from({ length: SEATS }, (_, seat) => (
          <Seat
            key={seat}
            seat={seat}
            bid={state.bids[seat]}
            isDealer={seat === state.dealer}
            sittingOut={seat === state.sittingOut}
            cards={seat === HUMAN ? [] : state.hands[seat]}
            faceUp={faceUp}
          />
        ))}

        <Hand
          cards={state.hands[HUMAN]}
          playable={playable}
          onPick={pick}
          sittingOut={state.sittingOut === HUMAN}
        />

        <HandResult state={state} />

        <ActionDock state={state} busy={busy} onAct={onAct} onNext={onNext} onNewGame={onNewGame} />
      </div>
    </div>
  );
}
