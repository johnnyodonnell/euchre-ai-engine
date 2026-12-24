import { NAMES } from "../../engine/game";
import type { Bid, Card as CardType } from "../../engine/game";
import { bidLabel } from "../shared/labels";
import Card from "./Card";
import { SEAT_POS, at } from "./layout";
import "./Seat.css";

interface SeatProps {
  seat: number;
  bid: Bid | null;
  isDealer: boolean;
  sittingOut: boolean;
  // A bot's cards (face down unless Show cards is on). Empty for the human,
  // whose hand is drawn by <Hand>.
  cards: CardType[];
  faceUp: boolean;
}

export default function Seat({ seat, bid, isDealer, sittingOut, cards, faceUp }: SeatProps) {
  const label = bidLabel(bid, isDealer, sittingOut);
  const classes = ["seat", seat === 0 ? "is-human" : "", sittingOut ? "sitting-out" : ""]
    .filter(Boolean)
    .join(" ");
  return (
    <div className={classes} style={at(SEAT_POS[seat])}>
      {cards.length > 0 && !sittingOut && (
        <div className="seat-cards">
          {cards.map((card) => (
            <Card key={card.id} card={card} faceDown={!faceUp} size="sm" />
          ))}
        </div>
      )}
      <div className="seat-plate">
        <div className="seat-name">{NAMES[seat]}</div>
      </div>
      {label && <div className={`seat-label label-${label.kind}`}>{label.text}</div>}
    </div>
  );
}
