import { NAMES } from "../../engine/game";
import type { Bid, Card as CardType } from "../../engine/game";
import { bidLabel } from "../shared/labels";
import ThinkBar from "../shared/ThinkBar";
import Card from "./Card";
import { SEAT_POS, at } from "./layout";
import "./Seat.css";

interface SeatProps {
  seat: number;
  bid: Bid | null;
  isDealer: boolean;
  sittingOut: boolean;
  thinking: boolean;
  // A bot's cards, drawn face down. Empty for the human, whose hand is drawn by
  // <Hand>.
  cards: CardType[];
}

export default function Seat({ seat, bid, isDealer, sittingOut, thinking, cards }: SeatProps) {
  const label = bidLabel(bid, isDealer, sittingOut);
  const classes = ["seat", seat === 0 ? "is-human" : "", sittingOut ? "sitting-out" : ""]
    .filter(Boolean)
    .join(" ");
  return (
    <div className={classes} style={at(SEAT_POS[seat])}>
      {cards.length > 0 && !sittingOut && (
        <div className="seat-cards">
          {cards.map((card) => (
            <Card key={card.id} card={card} faceDown size="sm" />
          ))}
        </div>
      )}
      <div className="seat-plate">
        <div className="seat-name">{NAMES[seat]}</div>
      </div>
      {label && <div className={`seat-label label-${label.kind}`}>{label.text}</div>}
      {/* The key starts it again for each card, even if the bot plays two in a row. */}
      {thinking && <ThinkBar key={cards.length} name={NAMES[seat]} />}
    </div>
  );
}
