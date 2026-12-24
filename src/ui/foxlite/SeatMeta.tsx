import { NAMES } from "../../engine/game";
import type { Bid } from "../../engine/game";
import { bidLabel } from "../shared/labels";

interface SeatMetaProps {
  seat: number;
  bid: Bid | null;
  isDealer: boolean;
  sittingOut: boolean;
}

// A seat's name with a pill for its bid (or that it sits out) and a D pill for
// the dealer.
export default function SeatMeta({ seat, bid, isDealer, sittingOut }: SeatMetaProps) {
  const label = bidLabel(bid, isDealer, sittingOut);
  return (
    <div className="seat__meta">
      <span className="seat__name">{NAMES[seat]}</span>
      {isDealer && (
        <span className="pill pill--dealer" title="Dealer">
          D
        </span>
      )}
      {label && <span className={`pill pill--${label.kind}`}>{label.text}</span>}
    </div>
  );
}
