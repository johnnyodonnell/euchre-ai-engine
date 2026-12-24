import { NAMES, SUIT_NAMES } from "../engine/game";
import type { Bid, Card as CardType } from "../engine/game";
import Card, { suitSymbol } from "./Card";
import { SEAT_POS, at } from "./layout";
import "./Seat.css";

// The tab above a plate: the seat's latest bid this hand, or that it sits out.
function seatLabel(
  bid: Bid | null,
  isDealer: boolean,
  sittingOut: boolean,
): { text: string; kind: string } | null {
  if (sittingOut) return { text: "Sitting out", kind: "muted" };
  if (!bid) return null;
  if (bid.kind === "pass") return { text: "Pass", kind: "muted" };
  const made =
    bid.kind === "order-up"
      ? isDealer
        ? "Pick it up"
        : "Order up"
      : `${suitSymbol(bid.suit)} ${SUIT_NAMES[bid.suit]}`;
  return bid.alone ? { text: `${made} · Alone`, kind: "alone" } : { text: made, kind: "made" };
}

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
  const label = seatLabel(bid, isDealer, sittingOut);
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
