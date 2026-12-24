import type { Bid, Card as CardType } from "../../engine/game";
import Card from "./Card";
import SeatMeta from "./SeatMeta";

interface BotSeatProps {
  seat: number;
  cards: CardType[];
  bid: Bid | null;
  isDealer: boolean;
  sittingOut: boolean;
  faceUp: boolean;
  // Ada and Boyd sit at the sides, with their name to the right of their cards.
  side?: boolean;
}

// A bot: its cards overlapped (face down unless Show cards is on), then its
// name and pills, below them or (at the sides) to their right. A bot that sits
// out shows no cards.
export default function BotSeat({ seat, cards, bid, isDealer, sittingOut, faceUp, side }: BotSeatProps) {
  const classes = ["seat", side ? "seat--side" : "", sittingOut ? "seat--out" : ""];
  return (
    <div className={classes.filter(Boolean).join(" ")}>
      <div className="fan">
        {!sittingOut && cards.map((card) => <Card key={card.id} card={card} faceDown={!faceUp} />)}
      </div>
      <SeatMeta seat={seat} bid={bid} isDealer={isDealer} sittingOut={sittingOut} />
    </div>
  );
}
