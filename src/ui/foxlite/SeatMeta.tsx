import { NAMES } from "../../engine/game";
import type { Bid } from "../../engine/game";
import { bidLabel } from "../shared/labels";

interface SeatMetaProps {
  seat: number;
  bid: Bid | null;
  // The dealer orders up as "Pick it up". (The dealer button itself sits in
  // the table box.)
  isDealer: boolean;
  sittingOut: boolean;
}

// A seat's name with a pill for its bid, or that it sits out.
export default function SeatMeta({ seat, bid, isDealer, sittingOut }: SeatMetaProps) {
  const label = bidLabel(bid, isDealer, sittingOut);
  return (
    <div className="seat__meta">
      <span className="seat__name">{NAMES[seat]}</span>
      {label && <span className={`pill pill--${label.kind}`}>{label.text}</span>}
    </div>
  );
}
