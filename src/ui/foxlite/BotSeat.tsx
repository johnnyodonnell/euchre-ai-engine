import type { Bid, Card as CardType } from "../../engine/game";
import Card from "./Card";
import SeatMeta from "./SeatMeta";

interface BotSeatProps {
  seat: number;
  cards: CardType[];
  bid: Bid | null;
  isDealer: boolean;
  sittingOut: boolean;
  // Where the bot sits, which puts its name on the outer side of its cards:
  // above Partner's (top), left of Ada's, right of Boyd's.
  side: "top" | "left" | "right";
}

// A bot: its cards overlapped, face down, then its name and pills on the outer
// side, away from the table. A bot that sits out shows no cards.
export default function BotSeat({ seat, cards, bid, isDealer, sittingOut, side }: BotSeatProps) {
  const classes = ["seat", side === "top" ? "seat--top" : `seat--side seat--${side}`, sittingOut ? "seat--out" : ""];
  return (
    <div className={classes.filter(Boolean).join(" ")}>
      <div className="fan">
        {!sittingOut && cards.map((card) => <Card key={card.id} card={card} faceDown />)}
      </div>
      <SeatMeta seat={seat} bid={bid} isDealer={isDealer} sittingOut={sittingOut} />
    </div>
  );
}
