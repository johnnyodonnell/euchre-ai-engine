import type { Card as CardType, Play } from "../../engine/game";
import Card from "./Card";
import { KITTY_POS, TRICK_POS, at } from "./layout";
import "./Center.css";

interface CenterProps {
  // While bidding: the turned-up card (face down in round 2).
  upcard: CardType | null;
  upcardFaceDown: boolean;
  trick: Play[];
  trickWinner: number | null;
}

// The middle of the felt: the kitty while bidding, then the trick, each card
// in front of the seat that played it.
export default function Center({ upcard, upcardFaceDown, trick, trickWinner }: CenterProps) {
  return (
    <>
      {upcard && (
        <div className="kitty" style={at(KITTY_POS)}>
          <div className="kitty-under">
            <Card faceDown />
          </div>
          <Card card={upcard} faceDown={upcardFaceDown} />
        </div>
      )}
      {trick.map((p) => (
        <div key={p.card.id} className="trick-card" style={at(TRICK_POS[p.seat])}>
          <Card card={p.card} lit={trickWinner === p.seat} />
        </div>
      ))}
    </>
  );
}
